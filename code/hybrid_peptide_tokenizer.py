"""Hybrid-granularity peptide tokenizer: HELM -> concatenable monomer SMILES -> tokens -> SMILES.

Two encodings share one monomer renderer:

  scheme="original"  the design in the discussion: only unmodified, uncrosslinked L-residues get a
                     one-letter macro; everything else is spelled out inside <m> ... </m>, with the
                     ring-closure label (%91..%99) written inline.
  scheme="link"      revised: D- and N-methyl versions of the 20 residues are macros too, and
                     cross-residue bonds are separate link tokens (<R1>, <R2>, <R3> + %9x) placed
                     after the residue, so cyclising a residue no longer forces it to be spelled out.

Decoding never consults the monomer library or RDKit: it is macro expansion plus string joining.

Every token carries r_idx (residue slot). g_idx is simply the position in the list.
"""
from __future__ import annotations
import json
import random
import re
import sys
from collections import Counter
from functools import lru_cache

import pandas as pd
from rdkit import Chem

LINKS = [f"%{i}" for i in range(91, 100)]
SPECIAL = ["<pad>", "<bos>", "<eos>", "<mask>", "<unk>", "<m>", "</m>", "<chain>",
           "<N_H>", "<C_OH>", "<R1>", "<R2>", "<R3>"] + LINKS
# bracket atoms are split character by character only if the whole atom is not in the vocabulary
ATOM_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|%\d\d|[BCNOPSFIbcnops]|[()=#\-+\\/.:~@*$]|\d)")
L_AA = "ACDEFGHIKLMNPQRSTVWY"


class TokenizerError(ValueError):
    pass


# --------------------------------------------------------------------------- monomer rendering

def _load_mol(smi: str):
    """Library SMILES -> (mol, {'R1': dummy_idx, ...})."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise TokenizerError(f"unparseable monomer {smi!r}")
    r = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            lab = a.GetPropsAsDict().get("atomLabel", "")
            n = a.GetNeighbors()[0]
            if lab.startswith("_R"):
                key = lab[1:]
            else:                                   # unlabelled: N side is R1, carbonyl side is R2
                key = "R1" if n.GetSymbol() == "N" else "R2"
            if key in r:
                raise TokenizerError(f"duplicate {key} in {smi!r}")
            r[key] = a.GetIdx()
    return m, r


def render(smi: str) -> str:
    """Write a monomer as '{R1}...{R2}' with the N-side first, the C-side last at depth 0.

    '{R3}' marks a side-chain attachment point in place. The marker is always a neighbour written in
    the position it occupies in the string, so replacing it keeps tetrahedral parity.
    """
    m, r = _load_mol(smi)
    n = m.GetNumAtoms()
    start = r.get("R1")
    end = r.get("R2")
    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=True))
    if start is None:
        cand = [a.GetIdx() for a in m.GetAtoms() if a.GetIdx() != end and a.GetAtomicNum() > 0]
        # prefer a free alpha-amine, then any terminal atom: this keeps residue-like caps readable
        patt = Chem.MolFromSmarts("[NX3;!$(NC=O)]-[CX4]-C(=O)[#0]")
        hit = m.GetSubstructMatch(patt)
        if hit:
            start = hit[0]
        else:
            start = min(cand, key=lambda i: (m.GetAtomWithIdx(i).GetDegree() > 1, ranks[i]))
    path = [start] if end is None else list(Chem.GetShortestPath(m, start, end))
    # non-canonical output follows atom order: side chains first, backbone path last
    rest = sorted((i for i in range(n) if i not in set(path)), key=lambda i: ranks[i])
    m2 = Chem.RenumberAtoms(m, rest + path)
    inv = {old: new for new, old in enumerate(rest + path)}
    for k, i in r.items():
        a = m2.GetAtomWithIdx(inv[i])
        for p in ("atomLabel", "dummyLabel"):
            if a.HasProp(p):
                a.ClearProp(p)
        a.SetIsotope(100 + int(k[1]))
    s = Chem.MolToSmiles(m2, rootedAtAtom=inv[start], canonical=False)
    for k in r:
        s = re.sub(rf"\[10{k[1]}\*\]", "{" + k + "}", s)
    if "R1" in r and not s.startswith("{R1}"):
        raise TokenizerError(f"R1 not first: {s}")
    while end is not None and not s.endswith("{R2}"):
        s = _pull_out_branch(s)
    return s


def _match_paren(s: str, i: int) -> int:
    d = 0
    for j in range(i, len(s)):
        d += (s[j] == "(") - (s[j] == ")")
        if d == 0:
            return j
    raise TokenizerError("unbalanced parentheses")


def _pull_out_branch(s: str) -> str:
    """X(..{R2})REST -> X(REST)..{R2}, flipping the parity of X when an odd number of swaps is made."""
    p = s.index("{R2}")
    stack = []
    for j in range(p):
        if s[j] == "(":
            stack.append(j)
        elif s[j] == ")":
            stack.pop()
    i = stack[0]                                         # outermost branch that holds R2
    e = _match_paren(s, i)
    branch, rest = s[i + 1:e], s[e + 1:]
    swaps, k = 1, 0                                      # later siblings: extra branches + the tail
    while k < len(rest) and rest[k] == "(":
        k = _match_paren(rest, k) + 1
        swaps += 1
    if k == len(rest):
        swaps -= 1
    new = rest[:k] + (f"({rest[k:]})" if rest[k:] else "") + branch
    j = i
    while s[j - 1] == ")":                               # skip earlier branches back to the atom
        d, q = 0, j - 1
        while True:
            d += (s[q] == ")") - (s[q] == "(")
            if d == 0:
                break
            q -= 1
        j = q
    head = s[:j]
    m = re.search(r"\[[^\]]*\](?:%\d\d|\d)*$", head)
    if m and "@" in m.group(0) and swaps % 2:
        a = m.group(0)
        a = a.replace("@@", "#").replace("@", "@@").replace("#", "@")
        head = head[:m.start()] + a
    return head + s[j:i] + new


def _attach_label(s: str, key: str, label: str) -> str:
    """Replace '{key}' by a ring-closure label written directly after its atom (strict OpenSMILES)."""
    if key == "R1":
        body = s[len("{R1}"):]
        m = ATOM_RE.match(body)
        atom = m.group(0)
        if "@" in atom:
            raise TokenizerError("chiral R1 attachment atom")
        return atom + label + body[m.end():]
    marker = "({%s})" % key if "({%s})" % key in s else "{%s}" % key
    i = s.index(marker)
    # walk back to the atom that owns the marker
    j, depth = i - 1, 0
    while j >= 0:
        c = s[j]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth < 0:                        # marker opens its own branch: owner is before '('
                depth = 0
        elif depth == 0 and not c.isdigit():
            break
        j -= 1
    k = j
    if s[j] == "]":
        k = s.rindex("[", 0, j)
    elif s[j - 1:j + 1] in ("Cl", "Br"):
        k = j - 1
    if "@" in s[k:j + 1]:
        raise TokenizerError("chiral link atom")
    e = j + 1
    while e < len(s) and s[e].isdigit():
        e += 1
    return s[:e] + label + s[e:i] + s[i + len(marker):]


def _cap(s: str, key: str) -> str:
    """Leaving-group cap for an unused attachment: OH on a carbonyl carbon, H elsewhere."""
    if key not in s:
        return s
    if key == "R1":
        return s[len("{R1}"):]
    marker = "({%s})" % key if "({%s})" % key in s else "{%s}" % key
    i = s.index(marker)
    acyl = re.search(r"C\(=O\)$", s[:i]) or s[:i].endswith("C") and s[i + len(marker):].startswith("=O")
    fill = marker.replace("{%s}" % key, "O") if acyl else ""
    return s[:i] + fill + s[i + len(marker):]


# --------------------------------------------------------------------------- tokenizer

class HybridPeptideTokenizer:
    def __init__(self, library_csv: str, scheme: str = "link"):
        if scheme not in ("original", "link"):
            raise ValueError(scheme)
        self.scheme = scheme
        lib = pd.read_csv(library_csv).dropna(subset=["smiles"])
        self.lib = dict(zip(lib.symbol, lib.smiles))
        self.alt = {}
        for sym, alts in zip(lib.symbol, lib.alt_symbols):
            if isinstance(alts, str):
                for a in re.split(r"[;,|]\s*", alts):
                    self.alt.setdefault(a.strip(), sym)
        self.macros = self._build_macros()                       # token -> template
        self.by_template = {v: k for k, v in self.macros.items()}
        self.merges: list[tuple[str, str]] = []
        self.rank: dict[tuple[str, str], int] = {}
        self.atoms: list[str] = []
        self.vocab: dict[str, int] = {}

    # -- library ---------------------------------------------------------------
    @lru_cache(maxsize=None)
    def template(self, sym: str) -> str:
        smi = self.lib.get(sym) or self.lib.get(self.alt.get(sym, ""))
        if smi is None and "*" in sym:              # inline monomer (PubChem style): the structure itself
            smi = sym
        if smi is None:
            raise TokenizerError(f"unknown monomer {sym}")
        return render(smi)

    def _build_macros(self):
        out = {f"<{a}>": self.template(a) for a in L_AA}
        if self.scheme == "link":
            for a in L_AA:
                t = out[f"<{a}>"]
                variants = {}
                if a != "G":
                    variants[f"<d{a}>"] = self._edit(a, d=True)
                if a != "P":
                    variants[f"<me{a}>"] = self._edit(a, me=True)
                    if a != "G":
                        variants[f"<med{a}>"] = self._edit(a, d=True, me=True)
                out.update(variants)
        return out

    def _edit(self, a, d=False, me=False):
        """D / N-methyl version of an L residue, built from its structure (not looked up by name)."""
        m, r = _load_mol(self.lib[a])
        rw = Chem.RWMol(m)
        nidx = rw.GetAtomWithIdx(r["R1"]).GetNeighbors()[0].GetIdx()
        cidx = rw.GetAtomWithIdx(r["R2"]).GetNeighbors()[0].GetIdx()
        ca = [x for x in Chem.GetShortestPath(m, nidx, cidx) if x not in (nidx, cidx)][0]
        if d:
            rw.GetAtomWithIdx(ca).InvertChirality()
        if me:
            c = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(nidx, c, Chem.BondType.SINGLE)
            rw.GetAtomWithIdx(nidx).SetNumExplicitHs(0)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        for k, i in r.items():
            mol.GetAtomWithIdx(i).SetProp("atomLabel", "_" + k)
        smi = Chem.MolToCXSmiles(mol)
        return render(smi)

    # -- HELM parsing ----------------------------------------------------------
    @staticmethod
    def parse_helm(helm: str):
        parts, depth, cur = [], 0, ""
        for ch in helm:                                       # "$" inside {...} belongs to an inline monomer
            depth += (ch == "{") - (ch == "}")
            if ch == "$" and depth == 0:
                parts.append(cur); cur = ""
            else:
                cur += ch
        parts.append(cur)
        chains, pos = [], {}
        if len(parts) < 2:
            raise TokenizerError("not a HELM string")
        for block in re.findall(r"(\w+)\{(.*?)\}(?=\||$)", parts[0]):
            cid, body = block
            if not cid.startswith("PEPTIDE"):
                raise TokenizerError(f"{cid}: only peptide chains are supported")
            mons, depth, cur = [], 0, ""
            for ch in body + ".":                             # split at "." outside brackets
                depth += (ch == "[") - (ch == "]")
                if ch == "." and depth == 0:
                    if not cur or cur[0] == "(":
                        raise TokenizerError(f"ambiguous or empty monomer {cur!r}")
                    mons.append(cur[1:-1] if cur[0] == "[" and cur[-1] == "]" else cur); cur = ""
                else:
                    cur += ch
            pos[cid] = len(chains)
            chains.append(mons)
        links = []
        for c in filter(None, parts[1].split("|")):
            m = re.fullmatch(r"(\w+),(\w+),(\d+):(R\d)-(\d+):(R\d)", c)
            if not m:
                raise TokenizerError(f"connection {c!r}")
            a, b, i, ri, j, rj = m.groups()
            links.append(tuple(sorted([(pos[a], int(i) - 1, ri), (pos[b], int(j) - 1, rj)])))
        return chains, sorted(links)

    # -- encoding --------------------------------------------------------------
    def residues(self, helm: str):
        """[(template, {Rk: %9x}, is_first, is_last, chain)], one per monomer."""
        chains, links = self.parse_helm(helm)
        if len(links) > len(LINKS):
            raise TokenizerError("more than 9 cross-residue bonds")
        lab = {}
        for name, (p, q) in zip(LINKS, links):
            for e in (p, q):
                if e in lab:
                    raise TokenizerError("attachment point used twice")
                lab[e] = name
        out = []
        for c, mons in enumerate(chains):
            for i, sym in enumerate(mons):
                L = {r: v for (cc, ii, r), v in lab.items() if (cc, ii) == (c, i)}
                out.append((self.template(sym), L, i == 0, i == len(mons) - 1, c))
        return out

    def encode(self, helm: str, p_unzip=0.0, p_drop=0.0, rng=random):
        """-> (tokens, r_idx). p_unzip / p_drop are the two training-time augmentations."""
        toks, ridx = [], []
        slot = -1
        prev = None
        for t, L, first, last, c in self.residues(helm):
            if prev is not None and c != prev:
                toks.append("<chain>"); ridx.append(slot + 1); slot += 1
            prev = c
            slot += 1
            if first and "R1" in t and "R1" not in L:
                toks.append("<N_H>"); ridx.append(slot); slot += 1
            if not first and "{R1}" not in t or not last and "{R2}" not in t:
                raise TokenizerError("chain interrupted: monomer lacks a backbone attachment")
            macro = self.by_template.get(t)
            use = macro is not None and (self.scheme == "link" or not L) and rng.random() >= p_unzip
            piece = [macro] if use else self._spell(t, L, first, last, p_drop, rng)
            if self.scheme == "link":
                for k in sorted(L):
                    if use or k != "R3":
                        piece += [f"<{k}>", L[k]]
            toks += piece; ridx += [slot] * len(piece)
            if last and "{R2}" in t and "R2" not in L:
                slot += 1
                toks.append("<C_OH>"); ridx.append(slot)
        return toks, ridx

    def _spell(self, t, L, first, last, p_drop, rng):
        s = t
        for k in ("R3", "R2", "R1"):
            if "{%s}" % k not in s:
                if k in L:
                    raise TokenizerError(f"{k} linked but absent")
                continue
            if k in L and (self.scheme == "original" or k == "R3"):
                s = _attach_label(s, k, L[k])
            elif k == "R3":
                s = _cap(s, k)
            else:
                s = s.replace("{%s}" % k, "", 1)
        return ["<m>"] + self.bpe(s, p_drop, rng) + ["</m>"]

    # -- BPE over monomer strings ----------------------------------------------
    @staticmethod
    def pretokenize(s: str):
        out = ATOM_RE.findall(s)
        if "".join(out) != s:
            raise TokenizerError(f"unlexable {s!r}")
        return out

    def _atoms(self, s):
        out = []
        for a in self.pretokenize(s):
            if self.vocab and a not in self.vocab and a[0] == "[":
                out += list(a)
            else:
                out.append(a)
        return out

    def bpe(self, s: str, p_drop=0.0, rng=random):
        w = self._atoms(s)
        while len(w) > 1:
            cand = [(self.rank[p], i) for i, p in enumerate(zip(w, w[1:]))
                    if p in self.rank and (p_drop == 0 or rng.random() >= p_drop)]
            if not cand:
                break
            r, _ = min(cand)
            a, b = self.merges[r]
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(w[i]); i += 1
            w = out
        return w

    def fit(self, helms, vocab_size=512, atom_min_count=2, max_unit=None):
        """Learn merges on the strings that are actually spelled out, one count per occurrence.

        max_unit caps a merged token at that many atom-level tokens. Without it, whole residues such as
        N[C@@H](Cc1ccccc1)C(=O) become ONE token and "spelling out" a residue teaches no chemistry.
        """
        words = Counter()
        for h in helms:
            try:
                for t, L, first, last, _ in self.residues(h):
                    if t in self.by_template and (self.scheme == "link" or not L):
                        continue
                    words["".join(self._spell(t, L, first, last, 0, random)[1:-1])] += 1
            except TokenizerError:
                continue
        for t in self.macros.values():                       # needed for unzipping
            words[re.sub(r"\{R\d\}", "", _cap(t, "R3"))] += 1
        split = {w: self.pretokenize(w) for w in words}
        ac = Counter()
        for w, p in split.items():
            for a in p:
                ac[a] += words[w]
        chars = sorted(set("[]@H+-0123456789" + "".join(ac)) | set("BCNOPSFIbcnops()=#/\\."))
        self.atoms = sorted(a for a, n in ac.items() if n >= atom_min_count and a not in LINKS)
        base = SPECIAL + list(self.macros) + sorted(set(self.atoms) | set(chars) - {"%"})
        n_merge = vocab_size - len(base)
        merges = []
        links = set(LINKS)                                    # link labels never merge
        while len(merges) < n_merge:
            pairs = Counter()
            for w, p in split.items():
                for q in zip(p, p[1:]):
                    if q[0] not in links and q[1] not in links and (
                            max_unit is None or len(ATOM_RE.findall(q[0] + q[1])) <= max_unit):
                        pairs[q] += words[w]
            if not pairs:
                break
            (a, b), n = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
            if n < 2:
                break
            merges.append((a, b))
            for w, p in split.items():
                out, i = [], 0
                while i < len(p):
                    if i + 1 < len(p) and p[i] == a and p[i + 1] == b:
                        out.append(a + b); i += 2
                    else:
                        out.append(p[i]); i += 1
                split[w] = out
        self.merges = merges
        self.rank = {m: i for i, m in enumerate(merges)}
        toks = base + [a + b for a, b in merges]
        self.vocab = {t: i for i, t in enumerate(dict.fromkeys(toks))}
        return self

    def ids(self, toks):
        u = self.vocab["<unk>"]
        return [self.vocab.get(t, u) for t in toks]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"scheme": self.scheme, "vocab": self.vocab, "merges": self.merges}, f, indent=0)

    @classmethod
    def load(cls, path, library_csv):
        with open(path) as f:
            d = json.load(f)
        t = cls(library_csv, d["scheme"])
        t.vocab, t.merges = d["vocab"], [tuple(m) for m in d["merges"]]
        t.rank = {m: i for i, m in enumerate(t.merges)}
        return t

    # -- decoding: macro expansion + string join only ----------------------------
    def decode(self, toks) -> str:
        out, i, n = [], 0, len(toks)
        while i < n:
            t = toks[i]; i += 1
            if t in ("<bos>", "<eos>", "<pad>", "<N_H>"):
                continue
            if t == "<C_OH>":
                out.append("O"); continue
            if t == "<chain>":
                out.append("."); continue
            if t == "<m>":
                j = toks.index("</m>", i)
                s = "".join(toks[i:j]); i = j + 1
                s = "{R1}" + s + "{R2}"
            elif t in self.macros:
                s = self.macros[t]
            else:
                raise TokenizerError(f"unexpected token {t}")
            while i + 1 < n and toks[i] in ("<R1>", "<R2>", "<R3>"):
                s = _attach_label(s, toks[i][1:-1], toks[i + 1]); i += 2
            s = _cap(s, "R3")
            out.append(s.replace("{R1}", "").replace("{R2}", ""))
        return "".join(out)


def atom_tokens(smiles: str):
    return ATOM_RE.findall(smiles)


HELM_COL = {"chembl": "helm_notation", "cremp": "helm", "cycpeptmpdb": "HELM", "propedia": "Peptide_HELM"}


def _self_test(repo):
    """Fit on the HELM-BERT corpus and compare every decoded peptide with the dataset's own SMILES."""
    lib = f"{repo}/data/monomer_library/helm_monomer_library.csv"
    data = {k: pd.read_csv(f"{repo}/data/mlm/{k}_deduplicated.csv", usecols=[c, "normalized_smiles"])
            for k, c in HELM_COL.items()}
    tok = HybridPeptideTokenizer(lib).fit([h for k, d in data.items() for h in d[HELM_COL[k]]])
    tok.save("hybrid_tokenizer_vocab.json")
    tok = HybridPeptideTokenizer.load("hybrid_tokenizer_vocab.json", lib)
    for k, d in data.items():
        exact = valid = unk = 0
        for h, ref in zip(d[HELM_COL[k]], d.normalized_smiles):
            t, _ = tok.encode(h)
            unk += sum(x not in tok.vocab for x in t)
            m = Chem.MolFromSmiles(tok.decode(t))
            valid += m is not None
            exact += m is not None and Chem.MolToSmiles(m) == Chem.CanonSmiles(ref)
        print(f"{k:12s} n={len(d)}  decodes to a valid molecule={valid}  identical canonical SMILES={exact}  unk={unk}")


if __name__ == "__main__":
    _self_test(sys.argv[1])
