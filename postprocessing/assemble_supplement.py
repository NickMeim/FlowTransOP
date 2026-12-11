"""Generate Supplementary Figures S1–S19 from the original statistical panels."""
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def gene_panels(data, out):
    table = pd.read_csv(data / "within_cell/gene_panel_correlations.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 6), sharex=True)
    for ax, split, label in zip(axes, ["train", "val"], ["a   Training", "b   Validation"]):
        subset = table[table.split == split]
        cells = sorted(subset.cell.unique())
        if len(cells) != 16:
            raise ValueError(f"Missing S6 cell lines in {split}")
        for i, cell in enumerate(cells):
            g = subset[subset.cell == cell]
            w = .45 * g.density.to_numpy() / subset.density.max()
            ax.fill_betweenx(g.r.to_numpy(), i-w, i+w, facecolor="white", edgecolor="#555", lw=.65)
            q = g.iloc[0]
            ax.vlines(i, q.low, q.high, lw=.65, color="black")
            ax.add_patch(plt.Rectangle((i-.1, q.q1), .2, q.q3-q.q1, fc="white", ec="black", lw=.65))
            ax.hlines(q["median"], i-.1, i+.1, lw=1, color="black")
        ax.set(title=label, ylabel="Gene-pair Pearson r", ylim=(-1, 1))
        ax.set_xticks(range(len(cells)), cells, rotation=40)
    fig.tight_layout()
    fig.savefig(out / "Figure_S6.png", dpi=300)
    plt.close(fig)


def assemble(root, out, data):
    panels = out / "components"
    panels.mkdir(exist_ok=True)
    rscript = os.environ.get("RSCRIPT", "Rscript")
    env = dict(os.environ, FLOWTRANSOP_PLOT_DIR=str(panels))
    scripts = ["plot_supplementary_figure_s1_no_structural_guidance.R", "evaluate5folds.R",
               "GPU_vs_CPU_implementation.R", "plot_archs4_evaluation.R", "plot_archs4_liver_evaluation.R",
               "plot_liver_mas_fibrosis_final_expression_mean.R"]
    for script in scripts:
        command = [rscript, script]
        if script == scripts[-1]:
            command.extend(["--out_dir", str(panels)])
        subprocess.run(command, cwd=root / "postprocessing", env=env, check=True)
    single = {1: "Supplementary_Figure_S1_no_structural_guidance", 2: "structure_vs_transact",
              3: "_diffInputs", 4: "transact_decoders_paired_vs_PairedGeneralizedtransop",
              10: "human_govaere_raw_human_plsr_loocv_scatter",
              11: "Supplementary_Figure_S12_real_data_baselines_combined"}
    for i, distribution in enumerate(("normal", "exponential", "gamma", "lognormal",
                                      "dirichlet", "poisson", "uniform", "xavier"), 12):
        single[i] = f"Supplementary_Figure_S12_random_{distribution}_combined"
    for n, stem in single.items():
        shutil.copyfile(panels / f"{stem}.png", out / f"Figure_S{n}.png")
    gene_panels(data, out)
    groups = {
        5: ["Supplementary_Figure_S5A_consensus_space_construction", "Supplementary_Figure_S5B_paired_vs_random_consensus",
            "Supplementary_Figure_S5C_random_subset_size_boxplots"],
        7: ["archs4_flowtransop_cycle_boxplots", "orthologue_evaluation_boxplots"],
        8: ["mmd_summary_lower_is_better", "expression_mmd_lower_is_better"],
        9: ["liver_reconstruction_evaluation_boxplots", "liver_expression_mmd_lower_is_better",
            "liver_latent_centroid_similarity", "liver_expression_centroid_similarity_all_genes"],
    }
    for number, stems in groups.items():
        width = 1900
        font = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), 40)
        parts = []
        for i, stem in enumerate(stems):
            panel_width = width // 2 if number == 9 and i < 3 else width
            with Image.open(panels / f"{stem}.png") as im:
                w = panel_width - 60
                plot = im.convert("RGB").resize((w, round(w * im.height / im.width)), Image.Resampling.LANCZOS)
            part = Image.new("RGB", (panel_width, plot.height), "white")
            part.paste(plot, (60, 0))
            ImageDraw.Draw(part).text((7, 3), chr(97+i), fill="black", font=font)
            parts.append(part)
        if number == 9:
            a, b, c, d = parts
            top = max(a.height, b.height + c.height)
            sheet = Image.new("RGB", (width, top + d.height), "white")
            for part, position in [(a, (0, 0)), (b, (a.width, 0)), (c, (a.width, b.height)), (d, (0, top))]:
                sheet.paste(part, position)
        else:
            sheet = Image.new("RGB", (width, sum(p.height for p in parts)), "white")
            top = 0
            for part in parts:
                sheet.paste(part, (0, top))
                top += part.height
        sheet.save(out / f"Figure_S{number}.png", dpi=(300, 300))
