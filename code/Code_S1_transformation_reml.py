#!/usr/bin/env python3
"""
Code S1 (revised, R4). Transformation comparison for CTT, D2G and HKW in a groundnut RIL population.

Produces, for every trait x transformation:
  * REML variance components (genotype, genotype x season, residual) with delta-method SEs
  * broad-sense heritability (H2) and its SE
  * boundary-corrected likelihood-ratio test for the genotype variance (Self & Liang, 1987)
  * -2logL, AIC and BIC from MAXIMUM-LIKELIHOOD fits, Jacobian-corrected to the raw-data scale
  * skewness, excess kurtosis and Shapiro-Wilk W of (a) the pooled transformed data,
    (b) the conditional residuals, (c) the total error y - Xb, and W of the genotype BLUPs
  * BLUPs, Spearman correlation with raw-data BLUPs and top-20 overlap
  * the composite index (Table 2) and its sensitivity versions (Table S7)

Model (CTT, HKW; replicate level):
    y_ijk = mu + S_j + R(S)_k(j) + g_i + (gs)_ij + e_ijk
    S_j, R(S)_k(j): FIXED season and replicate-within-season effects
    g_i ~ N(0, sg2), (gs)_ij ~ N(0, sgs2), e_ijk ~ N(0, se2): RANDOM
Model (D2G; one value per genotype x season):
    y_ij = mu + S_j + g_i + e_ij       (S_j fixed; g_i, e_ij random)

Estimation. The covariance matrix is block-diagonal by genotype; within a genotype V = A + sg2 * 11',
where A is block-diagonal by season with compound symmetry (se2*I + sgs2*J). A^-1 is available in
closed form and the genotype term is added with the Sherman-Morrison update, so no n x n matrix is formed.
  -2 l_REML = log|V| + log|X'V^-1X| + r'V^-1r      (constant (n-p) ln 2pi omitted)
  -2 l_ML   = log|V| +              r'V^-1r      (constant  n    ln 2pi omitted)
Variance components, H2, LRT and BLUPs use REML. Model-fit statistics use ML: the REML term
log|X'V^-1X| depends on the scale of V, so REML log-likelihoods of differently transformed responses
are not comparable even after Jacobian correction (for y' = a*y the REML + J deviance shifts by
-2p ln a; the ML + J deviance does not change). The omitted constants are identical for all
transformations of a trait.

Jacobian correction: -2logL(raw scale) = -2logL_ML(transformed) + J,  J = -2 * sum_i ln|dy'_i/dy_i|,
derivatives evaluated at the observed raw value y_i:
    log          y' = ln(y+c)                        dy'/dy = 1/(y+c)
    square-root  y' = sqrt(y+c)                      dy'/dy = 1/(2 sqrt(y+c))
    Box-Cox      y' = ((y+c)^lam - 1)/lam            dy'/dy = (y+c)^(lam-1)
    Yeo-Johnson  y' (y>=0) = ((y+1)^lam - 1)/lam     dy'/dy = (y+1)^(lam-1)
    arcsine      p = (y-ymin)/(ymax-ymin), pc = clip(p, cc, 1-cc), cc = 0.5/n, y' = asin(sqrt(pc)),
                 dy'/dy = 1/(2 sqrt(pc(1-pc)) (ymax-ymin))
c = 0 for every trait analysed here (all values > 0). lambda (Box-Cox, Yeo-Johnson) is estimated by
maximum likelihood on the pooled response.
AIC = -2logL(raw) + 2k, BIC = -2logL(raw) + k ln(n); k = fixed-effect columns + variance components
(+1 for lambda).

Arcsine. The arcsine square-root transformation is intended for binomial proportions; CTT, D2G and HKW
are not proportions. It is computed for CTT and HKW only and reported as a reference (Table S2
footnote); it is not part of Tables 1, 2, S3-S8 or the figures. For D2G it is not computed, because
519 of 644 values lie at the two clipped limits and its likelihood then depends on the clipping constant.

Composite index (Table 2). Six criteria, equal weight: |skewness|, |excess kurtosis| and Shapiro-Wilk W
of the conditional residuals, ML AIC (lambda counted), genotype LRT chi2 and SE(H2). Values are rounded
to the precision printed in the tables before ranking; ties receive the average rank.

Usage:
    python Code_S1_transformation_reml.py --data Data_Counting_Raw_Calculation.xlsx --out results/
    (optional: --reps 123 to use all three replicate columns; default 12)
Requires numpy, scipy, pandas, scikit-learn, openpyxl.
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.preprocessing import PowerTransformer

TRANSFORMS = ["raw", "log", "sqrt", "boxcox", "yeojohnson"]
LABEL = {"raw": "Raw", "log": "Log", "sqrt": "Square-root", "boxcox": "Box-Cox",
         "yeojohnson": "Yeo-Johnson", "arcsine": "Arcsine"}
REPLICATES_USED = (1, 2)


# ----------------------------------------------------------------------------------------------
# Mixed-model engine (REML or ML)
# ----------------------------------------------------------------------------------------------
class NestedREML:
    def __init__(self, df, fixed="season_rep", include_gxs=True, ml=False):
        df = df.reset_index(drop=True)
        self.df, self.y, self.n, self.include_gxs, self.ml = df, df["y"].to_numpy(float), len(df), include_gxs, ml
        keys = df["year"].astype(str) if fixed == "season" else df["year"].astype(str) + "_" + df["replicate"].astype(str)
        levels = sorted(keys.unique())
        self.X = (keys.to_numpy()[:, None] == np.array(levels)[None, :]).astype(float)
        self.p = self.X.shape[1]
        self.blocks, seasons_per_geno, reps = [], [], []
        for _, g in df.groupby("genotype", sort=True):
            idx = g.index.to_numpy()
            sub = [np.where(g["year"].to_numpy() == s)[0] for s in sorted(g["year"].unique())]
            self.blocks.append((idx, sub))
            seasons_per_geno.append(len(sub))
            reps += [len(s) for s in sub]
        self.genos = sorted(df["genotype"].unique())
        self.n_seasons = df["year"].nunique()
        self.ns_harm = len(seasons_per_geno) / np.sum(1.0 / np.array(seasons_per_geno))
        self.nr_harm = len(reps) / np.sum(1.0 / np.array(reps))

    def _vinv_apply(self, sub, v, sg2, sgs2, se2, a1, denom):
        av = np.empty_like(v)
        for loc in sub:
            m_s = len(loc)
            av[loc] = (v[loc] - sgs2 / (se2 + m_s * sgs2) * v[loc].sum()) / se2 if self.include_gxs else v[loc] / se2
        return av - sg2 * a1 * (a1 @ v) / denom

    def _block_terms(self, sub, m, sg2, sgs2, se2):
        a1, onesA1, logdetA = np.zeros(m), 0.0, 0.0
        for loc in sub:
            m_s = len(loc)
            if self.include_gxs:
                d = se2 + m_s * sgs2
                a1[loc] = 1.0 / d; onesA1 += m_s / d; logdetA += (m_s - 1) * np.log(se2) + np.log(d)
            else:
                a1[loc] = 1.0 / se2; onesA1 += m_s / se2; logdetA += m_s * np.log(se2)
        denom = 1.0 + sg2 * onesA1
        return a1, denom, logdetA + np.log(denom)

    def neg2reml(self, theta):
        """-2 log-likelihood (REML, or ML if self.ml) without the 2pi constant. theta = log(sg2, sgs2, se2)."""
        sg2, sgs2, se2 = np.exp(theta)
        if not self.include_gxs:
            sgs2 = 0.0
        logdet, XtVX, XtVy, ytVy = 0.0, np.zeros((self.p, self.p)), np.zeros(self.p), 0.0
        for idx, sub in self.blocks:
            a1, denom, ld = self._block_terms(sub, len(idx), sg2, sgs2, se2)
            logdet += ld
            Xb, yb = self.X[idx], self.y[idx]
            VX = np.column_stack([self._vinv_apply(sub, Xb[:, j], sg2, sgs2, se2, a1, denom) for j in range(self.p)])
            Vy = self._vinv_apply(sub, yb, sg2, sgs2, se2, a1, denom)
            XtVX += Xb.T @ VX; XtVy += Xb.T @ Vy; ytVy += yb @ Vy
        beta = np.linalg.solve(XtVX, XtVy)
        self.beta = beta
        quad = ytVy - XtVy @ beta
        return logdet + quad if self.ml else logdet + np.linalg.slogdet(XtVX)[1] + quad

    def fit(self):
        v = np.var(self.y)
        x0 = np.log([0.3 * v, 0.1 * v if self.include_gxs else 1e-8, 0.5 * v])
        if self.include_gxs:
            r = minimize(self.neg2reml, x0, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10})
            r = minimize(self.neg2reml, r.x, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-8, "fatol": 1e-8})
            self.theta = r.x
        else:
            f = lambda t: self.neg2reml(np.array([t[0], -30.0, t[1]]))
            r = minimize(f, x0[[0, 2]], method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-8, "fatol": 1e-8})
            self.theta = np.array([r.x[0], -30.0, r.x[1]])
        self.neg2ll = self.neg2reml(self.theta)
        self.sg2, self.sgs2, self.se2 = np.exp(self.theta)
        if not self.include_gxs:
            self.sgs2 = 0.0
        return self

    def neg2ll_without_genotype(self):
        if self.include_gxs:
            f = lambda t: self.neg2reml(np.array([-30.0, t[0], t[1]]))
            x0 = np.log([0.1 * np.var(self.y), 0.6 * np.var(self.y)])
        else:
            f = lambda t: self.neg2reml(np.array([-30.0, -30.0, t[0]]))
            x0 = np.log([0.9 * np.var(self.y)])
        r = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-8, "fatol": 1e-8})
        val = r.fun
        self.neg2reml(self.theta)          # restore beta at the fitted model
        return val

    def covariance_of_components(self):
        act = [0, 1, 2] if self.include_gxs else [0, 2]
        full = self.theta.copy()
        def f(t):
            z = full.copy(); z[act] = t; return self.neg2reml(z)
        t0, h = full[act], 1e-3
        k = len(act); H = np.zeros((k, k))
        for i in range(k):
            for j in range(i, k):
                e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
                H[i, j] = H[j, i] = (f(t0 + e_i + e_j) - f(t0 + e_i - e_j) - f(t0 - e_i + e_j) + f(t0 - e_i - e_j)) / (4 * h * h)
        self.neg2reml(self.theta)
        cov_log = np.linalg.inv(0.5 * H)
        comp = np.exp(full[act])
        return act, np.outer(comp, comp) * cov_log

    def heritability(self):
        ns = self.n_seasons if self.include_gxs else self.ns_harm
        nr = self.nr_harm if self.include_gxs else 1.0
        comp = np.array([self.sg2, self.sgs2, self.se2])
        def H2(c):
            return c[0] / (c[0] + (c[1] / ns if self.include_gxs else 0.0) + c[2] / (ns * nr))
        act, cov = self.covariance_of_components()
        grad = np.zeros(3)
        for i in range(3):
            d = np.zeros(3); d[i] = 1e-6 * max(comp[i], 1e-12)
            grad[i] = (H2(comp + d) - H2(comp - d)) / (2 * d[i])
        g = grad[act]
        se_comp = np.zeros(3); se_comp[act] = np.sqrt(np.clip(np.diag(cov), 0, None))
        return H2(comp), float(np.sqrt(max(g @ cov @ g, 0.0))), se_comp

    def blups_and_residuals(self):
        """Genotype BLUPs, conditional residuals e = y - Xb - g - gs, total error r = y - Xb, fitted values."""
        r = self.y - self.X @ self.beta
        e = np.empty_like(r); fitted = np.empty_like(r)
        sgs2 = self.sgs2 if self.include_gxs else 0.0
        out = {}
        for gname, (idx, sub) in zip(self.genos, self.blocks):
            a1, denom, _ = self._block_terms(sub, len(idx), self.sg2, sgs2, self.se2)
            vr = self._vinv_apply(sub, r[idx], self.sg2, sgs2, self.se2, a1, denom)
            g = self.sg2 * vr.sum()
            out[gname] = g
            u = np.full(len(idx), g)
            if self.include_gxs:
                for loc in sub:
                    u[loc] += sgs2 * vr[loc].sum()
            e[idx] = r[idx] - u
            fitted[idx] = self.y[idx] - e[idx]
        return out, e, r, fitted


# ----------------------------------------------------------------------------------------------
# Transformations and Jacobian terms
# ----------------------------------------------------------------------------------------------
def transform(y, name, cc_factor=0.5):
    """Return (y_transformed, sum_i ln|dy'/dy|, lambda, n_clipped)."""
    y = np.asarray(y, float); n = len(y)
    if name == "raw":
        return y, 0.0, None, 0
    if name == "log":
        c = 0.0 if y.min() > 0 else 1 - y.min()
        return np.log(y + c), -np.log(y + c).sum(), None, 0
    if name == "sqrt":
        c = 0.5 if y.min() <= 0 else 0.0
        return np.sqrt(y + c), -np.log(2 * np.sqrt(y + c)).sum(), None, 0
    if name == "boxcox":
        c = 0.0 if y.min() > 0 else 1 - y.min()
        yt, lam = stats.boxcox(y + c)
        return yt, ((lam - 1) * np.log(y + c)).sum(), lam, 0
    if name == "yeojohnson":
        pt = PowerTransformer("yeo-johnson", standardize=False)
        yt = pt.fit_transform(y.reshape(-1, 1)).ravel(); lam = pt.lambdas_[0]
        return yt, ((lam - 1) * np.log1p(y)).sum(), lam, 0
    if name == "arcsine":
        rng = y.max() - y.min(); p = (y - y.min()) / rng
        cc = cc_factor / n; pc = np.clip(p, cc, 1 - cc)
        logd = -np.log(2 * np.sqrt(pc * (1 - pc)) * rng)
        return np.arcsin(np.sqrt(pc)), logd.sum(), None, int(((p < cc) | (p > 1 - cc)).sum())
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def read_workbook(path):
    """Long table (trait, year, genotype, replicate, value) from sheet 10_All_cells of the data workbook."""
    d = pd.read_excel(path, sheet_name="10_All_cells")
    long = d.melt(id_vars=["trait", "year", "genotype"], value_vars=["rep1", "rep2", "rep3"],
                  var_name="replicate", value_name="y")
    long["replicate"] = long["replicate"].str[-1].astype(int)
    return long


def load_trait(long, trait, hkw_zeros="missing", drop_years=()):
    d = long[(long.trait == trait) & long.replicate.isin(REPLICATES_USED)][["genotype", "year", "replicate", "y"]].copy()
    d = d[~d.year.isin(drop_years)]
    if trait == "HKW" and hkw_zeros == "missing":
        d.loc[d["y"] == 0, "y"] = np.nan                     # 32 zero records (16 RILs x 2 reps, 2023)
    d = d.dropna(subset=["y"]).reset_index(drop=True)
    if trait == "D2G":                                        # identical in every replicate column
        d = d.groupby(["genotype", "year"], as_index=False)["y"].first()
        d["replicate"] = 1
    return d


# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------
def analyse_trait(df, trait, names=None, keep_arrays=False):
    is_cs = trait != "D2G"
    fixed = "season_rep" if is_cs else "season"
    rows, blups, arrays = [], {}, {}
    for name in (names or TRANSFORMS):
        yt, sum_ln_d, lam, n_clip = transform(df["y"].values, name)
        w = df.copy(); w["y"] = yt
        m = NestedREML(w, fixed=fixed, include_gxs=is_cs).fit()                 # REML: genetics
        mml = NestedREML(w, fixed=fixed, include_gxs=is_cs, ml=True).fit()      # ML: model fit
        lrt = max(m.neg2ll_without_genotype() - m.neg2ll, 0.0)
        H2, se_H2, se_comp = m.heritability()
        b, e, r, fitted = m.blups_and_residuals()
        J = -2 * sum_ln_d
        k = m.p + (3 if is_cs else 2) + (1 if lam is not None else 0)
        n2 = mml.neg2ll + J
        rows.append(dict(
            trait=trait, transformation=name, n=m.n, p=m.p, k=k, lambda_=lam, n_clipped=n_clip, J=J,
            neg2logL=n2, AIC=n2 + 2 * k, BIC=n2 + k * np.log(m.n),
            AIC_REML_J_submitted_method=m.neg2ll + J + 2 * (k - (1 if lam is not None else 0)),
            LRT_chi2=lrt, LRT_P=0.5 * stats.chi2.sf(lrt, 1),
            sigma2_g=m.sg2, se_sigma2_g=se_comp[0],
            sigma2_gs=m.sgs2 if is_cs else np.nan, se_sigma2_gs=se_comp[1] if is_cs else np.nan,
            sigma2_e=m.se2, se_sigma2_e=se_comp[2], H2=H2, se_H2=se_H2,
            pooled_skew=stats.skew(yt), pooled_kurt=stats.kurtosis(yt),
            pooled_W=stats.shapiro(yt)[0], pooled_W_P=stats.shapiro(yt)[1],
            resid_skew=stats.skew(e), resid_kurt=stats.kurtosis(e),
            resid_W=stats.shapiro(e)[0], resid_W_P=stats.shapiro(e)[1],
            total_skew=stats.skew(r), total_kurt=stats.kurtosis(r), total_W=stats.shapiro(r)[0],
            blup_W=stats.shapiro(np.array(list(b.values())))[0]))
        blups[name] = b
        if keep_arrays:
            arrays[name] = dict(y=yt, e=e, fitted=fitted, std_e=e / np.sqrt(m.se2), blups=b,
                                year=w["year"].values)
    out = pd.DataFrame(rows)
    ref = pd.Series(blups["raw"]); top = set(ref.nlargest(20).index)
    out["spearman_vs_raw"] = [stats.spearmanr(pd.Series(blups[t]).reindex(ref.index), ref)[0] for t in out.transformation]
    out["top20_overlap"] = [len(top & set(pd.Series(blups[t]).nlargest(20).index)) for t in out.transformation]
    return (out, arrays) if keep_arrays else out


def _rank(s, higher_better=False, dec=4):
    s = pd.Series(s).astype(float).round(dec)
    return (-s if higher_better else s).rank(method="average")


CRITERIA = {   # column, higher_better, rounding (matches printed precision)
    "skew": (lambda d, b: d[f"{b}_skew"].abs(), False, 3),
    "kurt": (lambda d, b: d[f"{b}_kurt"].abs(), False, 3),
    "W":    (lambda d, b: d[f"{b}_W"], True, 4),
    "AIC":  (lambda d, b: d["AIC"], False, 1),
    "LRT":  (lambda d, b: d["LRT_chi2"], True, 2),
    "SE":   (lambda d, b: d["se_H2"], False, 4),
}


def composite(d, basis="resid", use=("skew", "kurt", "W", "AIC", "LRT", "SE"), weights=None):
    d = d.copy()
    for c in use:
        f, hb, dec = CRITERIA[c]
        d["rank_" + c] = _rank(f(d, basis), hb, dec).values
    w = np.array([1.0 if weights is None else weights[c] for c in use])
    d["composite"] = (d[["rank_" + c for c in use]].values * w).sum(1) / w.sum()
    return d


def sensitivity(res):
    """Table S7: winner and runner-up under alternative index definitions."""
    defs = [
        ("F (Table 2): conditional-residual normality, six criteria", dict(basis="resid")),
        ("A: pooled-data normality, six criteria", dict(basis="pooled")),
        ("T: total-error normality (Gurka et al., 2006), six criteria", dict(basis="total")),
        ("D: as F, normality group weighted 1/4", dict(basis="resid", weights=dict(skew=1/3, kurt=1/3, W=1/3, AIC=1, LRT=1, SE=1))),
        ("G: as F without genetic-signal criteria (normality + AIC)", dict(basis="resid", use=("skew", "kurt", "W", "AIC"))),
        ("H: AIC + LRT + SE(H2) only (no normality)", dict(basis="resid", use=("AIC", "LRT", "SE"))),
    ]
    rows = []
    for label, kw in defs:
        row = {"Index definition": label}
        for tr in ["CTT", "D2G", "HKW"]:
            c = composite(res[res.trait == tr], **kw).sort_values(["composite", "transformation"])
            best = c.iloc[0]; second = c.iloc[1]
            tied = c[np.isclose(c.composite.round(2), round(best.composite, 2))]
            row[tr] = "; ".join(f"{LABEL[t]} {v:.2f}" for t, v in zip(tied.transformation, tied.composite.round(2))) \
                + ("" if len(tied) > 1 else f" (next: {LABEL[second.transformation]} {second.composite:.2f})")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    global REPLICATES_USED
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Data_Counting_Raw_Calculation.xlsx")
    ap.add_argument("--out", default="results")
    ap.add_argument("--reps", default="12", help="replicate columns used for CTT/HKW: 12 (default) or 123")
    a = ap.parse_args()
    REPLICATES_USED = tuple(int(c) for c in a.reps)
    os.makedirs(a.out, exist_ok=True)
    long = read_workbook(a.data)

    res = pd.concat([analyse_trait(load_trait(long, t), t) for t in ["CTT", "D2G", "HKW"]], ignore_index=True)
    res.to_csv(os.path.join(a.out, "results_main.csv"), index=False)

    comp = pd.concat([composite(res[res.trait == t]) for t in ["CTT", "D2G", "HKW"]], ignore_index=True)
    comp.to_csv(os.path.join(a.out, "table2_composite.csv"), index=False)
    sensitivity(res).to_csv(os.path.join(a.out, "tableS7_index_sensitivity.csv"), index=False)

    # arcsine reference values (Table S2 footnote): CTT and HKW only
    arc = pd.concat([analyse_trait(load_trait(long, t), t, names=["raw", "arcsine"]) for t in ["CTT", "HKW"]])
    arc[arc.transformation == "arcsine"].to_csv(os.path.join(a.out, "arcsine_reference.csv"), index=False)

    # Table S8: HKW sensitivity to the 2023 zero records
    s8 = []
    for label, kw in [("zeros set to missing (as analysed)", {}), ("zeros kept as 0", dict(hkw_zeros="keep")),
                      ("all 2023 HKW removed", dict(drop_years=(2023,)))]:
        r = analyse_trait(load_trait(long, "HKW", **kw), "HKW"); r.insert(0, "scenario", label); s8.append(r)
    pd.concat(s8).to_csv(os.path.join(a.out, "tableS8_hkw_zeros.csv"), index=False)
    print(comp[["trait", "transformation", "composite"]].to_string(index=False))


if __name__ == "__main__":
    main()
