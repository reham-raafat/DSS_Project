"""
Decision Support System (DSS) - AHP vs TOPSIS
Run with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dss import defaults
from dss.ahp import METHODS, SAATY_VALUES, ahp_rank, build_pairwise_matrix, format_saaty
from dss.analysis import combined_ranking, sensitivity_table, spearman
from dss.topsis import topsis

st.set_page_config(page_title="DSS - AHP vs TOPSIS", page_icon="📊", layout="wide")

TYPE_OPTIONS = ["Benefit", "Cost"]


# --------------------------------------------------------------------------- state
def init_state():
    ss = st.session_state
    ss.setdefault("company", defaults.COMPANY)
    ss.setdefault("company_info", defaults.COMPANY_INFO)
    ss.setdefault("problem", defaults.PROBLEM)
    ss.setdefault("objective", defaults.OBJECTIVE)
    ss.setdefault("matrix_values", defaults.matrix_df())
    ss.setdefault("matrix_version", 0)
    ss.setdefault("matrix_sig", None)
    ss.setdefault("results", None)


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Name"] = df["Name"].fillna("").astype(str).str.strip()
    return df[df["Name"] != ""].reset_index(drop=True)


init_state()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📊 DSS")
    st.caption("Decision Support System\nTechniques: **AHP** and **TOPSIS**")
    st.markdown(
        "**How to use**\n"
        "1. Define the problem and alternatives (tab A)\n"
        "2. Enter criteria, data and weights (tab B)\n"
        "3. Check the calculations (tab C)\n"
        "4. Read the recommendation (tab D)"
    )
    if st.button("Reset to example data"):
        st.session_state.clear()
        st.rerun()

st.title("Decision Support System: AHP vs TOPSIS")
st.caption(f"Case: {st.session_state.company}")

tab_a, tab_b, tab_c, tab_d = st.tabs(
    ["A. Problem Definition", "B. Data Input", "C. Apply Decision Techniques", "D. Results & Recommendation"]
)

# =========================================================================== A
with tab_a:
    st.subheader("A. Problem Definition")
    c1, c2 = st.columns(2)
    with c1:
        st.text_input("Company / organization", key="company")
        st.text_area("Company description", key="company_info", height=110)
    with c2:
        st.text_area("Business problem", key="problem", height=110)
        st.text_area("Decision objective", key="objective", height=110)

    st.markdown("#### Alternatives")
    st.caption("Add or delete rows. Every alternative needs a unique name.")
    alts_raw = st.data_editor(
        defaults.alternatives_df(),
        num_rows="dynamic",
        key="alts_editor",
        column_config={
            "Name": st.column_config.TextColumn("Name", required=True),
            "Description": st.column_config.TextColumn("Description"),
        },
    )
alts_df = clean_names(alts_raw)
alt_names = alts_df["Name"].tolist()

# =========================================================================== B
with tab_b:
    st.subheader("B. Data Input")

    st.markdown("#### 1) Criteria")
    st.caption(
        "**Benefit** = higher is better (Quality, Profit). **Cost** = lower is better (Cost, Time, Risk). "
        "Add or delete rows to change the criteria."
    )
    crit_raw = st.data_editor(
        defaults.criteria_df(),
        num_rows="dynamic",
        key="crit_editor",
        column_config={
            "Name": st.column_config.TextColumn("Name", required=True),
            "Type": st.column_config.SelectboxColumn("Type", options=TYPE_OPTIONS, required=True),
            "Unit": st.column_config.TextColumn("Unit"),
        },
    )
    crit_df = clean_names(crit_raw)
    crit_df["Type"] = crit_df["Type"].where(crit_df["Type"].isin(TYPE_OPTIONS), "Benefit")
    crit_names = crit_df["Name"].tolist()
    is_benefit = (crit_df["Type"] == "Benefit").to_numpy()

    st.markdown("#### 2) Decision matrix (performance of each alternative on each criterion)")
    st.caption("Every cell must be a number greater than 0. Edit the values directly in the table.")

    sig = (tuple(alt_names), tuple(crit_names))
    if st.session_state.matrix_sig != sig:
        prev = st.session_state.matrix_values
        st.session_state.matrix_base = prev.reindex(index=alt_names, columns=crit_names)
        st.session_state.matrix_sig = sig
        st.session_state.matrix_version += 1

    matrix_edit = st.data_editor(
        st.session_state.matrix_base,
        key=f"matrix_editor_{st.session_state.matrix_version}",
        column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in crit_names},
    )
    st.session_state.matrix_values = matrix_edit

    st.markdown("#### 3) Criteria weights: pairwise comparison (Saaty 1-9 scale)")
    st.caption(
        "For each pair, say how much more important the LEFT criterion is than the right one. "
        "Move the slider right (towards 9) if the first criterion is more important, "
        "left (towards 1/9) if the second one is, and keep 1 if they are equal."
    )
    n_crit = len(crit_names)
    upper = {}
    cols = st.columns(2)
    k = 0
    for i in range(n_crit):
        for j in range(i + 1, n_crit):
            with cols[k % 2]:
                upper[(i, j)] = st.select_slider(
                    f"{crit_names[i]}  vs  {crit_names[j]}",
                    options=SAATY_VALUES,
                    value=defaults.PAIRWISE.get((i, j), 1.0),
                    format_func=format_saaty,
                    key=f"pw_{i}_{j}",
                    help=f"Right = {crit_names[i]} more important, left = {crit_names[j]} more important.",
                )
            k += 1
    st.info("Probabilities are not needed: AHP and TOPSIS work with certain (deterministic) data.")

# --------------------------------------------------------------------------- validation
errors = []
if len(alt_names) < 2:
    errors.append("Define at least 2 alternatives (tab A).")
if len(set(alt_names)) != len(alt_names):
    errors.append("Alternative names must be unique (tab A).")
if len(crit_names) < 2:
    errors.append("Define at least 2 criteria (tab B).")
if len(set(crit_names)) != len(crit_names):
    errors.append("Criteria names must be unique (tab B).")
if not errors:
    M = st.session_state.matrix_values.reindex(index=alt_names, columns=crit_names)
    if M.isna().any().any():
        errors.append("The decision matrix has empty cells. Fill every cell (tab B).")
    elif (M.to_numpy(dtype=float) <= 0).any():
        errors.append("All values in the decision matrix must be greater than 0 (tab B).")

# =========================================================================== C
with tab_c:
    st.subheader("C. Apply Decision Techniques")
    if errors:
        for e in errors:
            st.error(e)
        st.session_state.results = None
    else:
        X = M.to_numpy(dtype=float)
        A = build_pairwise_matrix(n_crit, upper)

        sub_ahp, sub_top = st.tabs(["Technique 1: AHP", "Technique 2: TOPSIS"])

        # ---------------- AHP
        with sub_ahp:
            method_label = st.selectbox("Method used to derive the criteria weights", list(METHODS))
            ahp = ahp_rank(A, X, is_benefit, METHODS[method_label])

            st.markdown("**Step 1: Pairwise comparison matrix of the criteria**")
            st.dataframe(pd.DataFrame(A, index=crit_names, columns=crit_names).round(3))

            st.markdown("**Step 2: Normalised matrix and criteria weights (priority vector)**")
            norm_df = pd.DataFrame(ahp["normalized_matrix"], index=crit_names, columns=crit_names)
            norm_df["Weight"] = ahp["weights"]
            st.dataframe(norm_df.round(4))

            st.markdown("**Step 3: Consistency check**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("λ max", f"{ahp['lambda_max']:.4f}")
            m2.metric("CI", f"{ahp['ci']:.4f}")
            m3.metric("RI", f"{ahp['ri']:.2f}")
            m4.metric("CR", f"{ahp['cr']:.4f}")
            if ahp["consistent"]:
                st.success("CR < 0.10: the judgements are consistent.")
            else:
                st.warning("CR ≥ 0.10: the judgements are inconsistent. Revise the pairwise comparisons in tab B.")

            st.markdown("**Step 4: Local priorities of the alternatives (one column per criterion)**")
            local_df = pd.DataFrame(ahp["local"], index=alt_names, columns=crit_names)
            st.dataframe(local_df.round(4))
            with st.expander("See the pairwise matrix of the alternatives for one criterion"):
                pick = st.selectbox("Criterion", crit_names, key="ahp_pick")
                jj = crit_names.index(pick)
                col = X[:, jj]
                mat = col[:, None] / col[None, :] if is_benefit[jj] else col[None, :] / col[:, None]
                st.dataframe(pd.DataFrame(mat, index=alt_names, columns=alt_names).round(3))
                st.caption(
                    "Benefit criterion: a(i,k) = x_i / x_k.  Cost criterion: a(i,k) = x_k / x_i "
                    "(a smaller value is better, so the ratio is inverted)."
                )

            st.markdown("**Step 5: Global scores = Σ (weight × local priority)**")
            ahp_df = pd.DataFrame({"AHP score": ahp["scores"], "Rank": ahp["ranks"]}, index=alt_names)
            st.dataframe(ahp_df.sort_values("Rank").round(4))

            with st.expander("Formulas used"):
                st.markdown(
                    "- Weights `w`: principal eigenvector of `A` (or geometric mean / normalised columns)\n"
                    "- `λmax = mean( (A·w) / w )`\n"
                    "- `CI = (λmax − n) / (n − 1)`,  `CR = CI / RI`  (RI = Saaty random index)\n"
                    "- `Score_i = Σ_j w_j · local_ij`  → highest score is best"
                )

        # ---------------- TOPSIS
        with sub_top:
            src = st.radio(
                "Criteria weights used by TOPSIS",
                ["Same weights as AHP", "Equal weights", "Manual weights"],
                horizontal=True,
            )
            if src == "Same weights as AHP":
                tw = ahp["weights"]
            elif src == "Equal weights":
                tw = np.full(n_crit, 1.0 / n_crit)
            else:
                raw = []
                mc = st.columns(min(n_crit, 5))
                for idx, name in enumerate(crit_names):
                    with mc[idx % len(mc)]:
                        raw.append(st.number_input(name, min_value=0.0, value=1.0, step=0.5, key=f"mw_{idx}"))
                raw = np.array(raw, dtype=float)
                tw = raw / raw.sum() if raw.sum() > 0 else np.full(n_crit, 1.0 / n_crit)
            st.write("Weights used:", dict(zip(crit_names, np.round(tw, 4))))

            top = topsis(X, tw, is_benefit)

            st.markdown("**Step 1: Decision matrix**")
            st.dataframe(pd.DataFrame(X, index=alt_names, columns=crit_names))
            st.markdown("**Step 2: Vector-normalised matrix**  r = x / √Σx²")
            st.dataframe(pd.DataFrame(top["normalized"], index=alt_names, columns=crit_names).round(4))
            st.markdown("**Step 3: Weighted normalised matrix**  v = w × r")
            st.dataframe(pd.DataFrame(top["weighted"], index=alt_names, columns=crit_names).round(4))
            st.markdown("**Step 4: Ideal (A+) and anti-ideal (A−) solutions**")
            st.dataframe(
                pd.DataFrame({"Ideal A+": top["ideal"], "Anti-ideal A-": top["anti_ideal"]}, index=crit_names)
                .T.round(4)
            )
            st.markdown("**Step 5: Distances and relative closeness**  C = D− / (D+ + D−)")
            top_df = pd.DataFrame(
                {
                    "D+ (to ideal)": top["d_plus"],
                    "D- (to anti-ideal)": top["d_minus"],
                    "Closeness C": top["closeness"],
                    "Rank": top["ranks"],
                },
                index=alt_names,
            )
            st.dataframe(top_df.sort_values("Rank").round(4))

            with st.expander("Formulas used"):
                st.markdown(
                    "- `r_ij = x_ij / √(Σ_i x_ij²)`  and  `v_ij = w_j · r_ij`\n"
                    "- Benefit: `A+ = max v_j`, `A− = min v_j`.  Cost: `A+ = min v_j`, `A− = max v_j`\n"
                    "- `D+_i = √Σ_j (v_ij − A+_j)²`,  `D−_i = √Σ_j (v_ij − A−_j)²`\n"
                    "- `C_i = D−_i / (D+_i + D−_i)` → highest closeness is best"
                )

        res = pd.DataFrame(
            {
                "AHP score": ahp["scores"],
                "AHP rank": ahp["ranks"],
                "TOPSIS closeness": top["closeness"],
                "TOPSIS rank": top["ranks"],
            },
            index=alt_names,
        )
        st.session_state.results = {
            "res": res, "ahp": ahp, "top": top, "tw": tw, "X": X,
            "alts": alt_names, "crits": crit_names, "benefit": is_benefit,
        }

# =========================================================================== D
with tab_d:
    st.subheader("D. Results & Recommendation")
    R = st.session_state.results
    if errors or R is None:
        st.info("Complete the inputs (tabs A and B) to see the results.")
    else:
        res, ahp, top = R["res"], R["ahp"], R["top"]
        alts, crits = R["alts"], R["crits"]

        cons = combined_ranking(res["AHP score"], res["TOPSIS closeness"], res["AHP rank"], res["TOPSIS rank"])
        cons.index = alts
        best_ahp = res["AHP rank"].idxmin()
        best_top = res["TOPSIS rank"].idxmin()
        final_best = cons["Final rank"].idxmin()

        if best_ahp == best_top:
            st.success(f"✅ Recommended decision: **{final_best}**. Both AHP and TOPSIS rank it first.")
        else:
            st.warning(
                f"AHP ranks **{best_ahp}** first, TOPSIS ranks **{best_top}** first. "
                f"Combining both rankings (average rank), the recommended decision is **{final_best}**."
            )

        st.markdown("#### Ranking of alternatives")
        table = res.join(cons[["Average rank", "Final rank"]]).sort_values("Final rank")
        st.dataframe(table.round(4))

        g1, g2 = st.columns(2)
        with g1:
            share = (res["AHP score"] / res["AHP score"].sum()).sort_values()
            sdf = pd.DataFrame({"Alternative": share.index, "Share of total score": share.values})
            fig = px.bar(sdf, x="Share of total score", y="Alternative", orientation="h",
                         title="AHP: normalised scores")
            st.plotly_chart(fig)
        with g2:
            cl = res["TOPSIS closeness"].sort_values()
            cdf = pd.DataFrame({"Alternative": cl.index, "Closeness to ideal (0-1)": cl.values})
            fig = px.bar(cdf, x="Closeness to ideal (0-1)", y="Alternative", orientation="h",
                         title="TOPSIS: closeness")
            st.plotly_chart(fig)

        st.markdown("#### Criteria weights")
        wdf = pd.DataFrame({"Criterion": crits, "AHP weights": ahp["weights"], "TOPSIS weights": R["tw"]})
        wlong = wdf.melt(id_vars="Criterion", var_name="Technique", value_name="Weight")
        fig = px.bar(wlong, x="Criterion", y="Weight", color="Technique", barmode="group")
        st.plotly_chart(fig)

        st.markdown("#### Comparison between the two techniques")
        rho = spearman(res["AHP rank"], res["TOPSIS rank"])
        same = int((res["AHP rank"] == res["TOPSIS rank"]).sum())
        k1, k2, k3 = st.columns(3)
        k1.metric("Spearman rank correlation", f"{rho:.2f}")
        k2.metric("Same rank in both", f"{same} of {len(alts)}")
        k3.metric("Same #1 choice", "Yes" if best_ahp == best_top else "No")
        st.markdown(
            "- **AHP** derives the weights from human judgements, checks their consistency and scores each alternative "
            "by a weighted sum of its relative performance. It is *compensatory* and uses ratios between alternatives.\n"
            "- **TOPSIS** measures the geometric distance to the best and the worst possible alternative. "
            "It is quick and needs only the data and the weights, but gives no consistency check.\n"
            "- Different rankings are normal: the techniques normalise the data differently "
            "(ratio shares in AHP, Euclidean distances in TOPSIS)."
        )

        st.markdown("#### Explanation of the recommended decision")
        j_best = [(c, alts[int(np.argmax(ahp["local"][:, jx]))]) for jx, c in enumerate(crits)]
        won = [c for c, a in j_best if a == final_best]
        idx = alts.index(final_best)
        weakest = crits[int(np.argmin(ahp["local"][idx] / ahp["local"].max(axis=0)))]
        top_w = crits[int(np.argmax(ahp["weights"]))]
        st.write(
            f"**{final_best}** gets an AHP score of {res.loc[final_best, 'AHP score']:.3f} "
            f"(rank {res.loc[final_best, 'AHP rank']}) and a TOPSIS closeness of "
            f"{res.loc[final_best, 'TOPSIS closeness']:.3f} (rank {res.loc[final_best, 'TOPSIS rank']}). "
            + (f"It is the best alternative on: {', '.join(won)}. " if won else "It is not the single best on any criterion, "
               "but it offers the best overall balance. ")
            + f"The most important criterion is **{top_w}** (weight {ahp['weights'].max():.2f}); "
            f"its relatively weakest criterion is **{weakest}**."
        )

        st.markdown("#### Sensitivity analysis")
        st.caption("What happens to the scores if the weight of one criterion changes (others keep their proportions)?")
        crit_pick = st.selectbox("Criterion to vary", crits, key="sens_pick")
        kk = crits.index(crit_pick)
        which = st.radio("Technique", ["AHP", "TOPSIS"], horizontal=True, key="sens_tech")
        if which == "AHP":
            fn = lambda w: ahp["local"] @ (w / w.sum())
            base = ahp["weights"]
            ylab = "AHP score"
        else:
            fn = lambda w: topsis(R["X"], w, R["benefit"])["closeness"]
            base = R["tw"]
            ylab = "TOPSIS closeness"
        sens = sensitivity_table(fn, base, kk, alts)
        long = sens.melt(id_vars="Weight of criterion", var_name="Alternative", value_name=ylab)
        fig = px.line(long, x="Weight of criterion", y=ylab, color="Alternative")
        fig.add_vline(x=float(base[kk]), line_dash="dot", annotation_text="current weight")
        st.plotly_chart(fig)

        st.download_button("Download results (CSV)", table.round(5).to_csv().encode("utf-8"),
                           file_name="dss_results.csv", mime="text/csv")

        with st.expander("Limitations and conclusion"):
            st.markdown(
                "- Results depend on the quality of the input data and on the subjective pairwise judgements.\n"
                "- AHP here derives the alternatives' pairwise matrices from the data (ratio scale); "
                "TOPSIS assumes the weighted criteria are fully compensatory.\n"
                "- Neither technique handles uncertainty or probabilities. Use Decision Analysis or Simulation for that.\n"
                "- **Conclusion:** using two different techniques on the same data increases confidence in the "
                "decision when they agree, and highlights close alternatives when they do not."
            )
