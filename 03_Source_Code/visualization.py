"""
visualization.py
----------------
Generates clean, beginner-friendly exploratory data analysis (EDA) charts
for the Rural Infrastructure Analysis mini-project (Simdega District, 2009)
and saves them to 04_Visualizations/.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def get_project_root() -> Path:
    """Return the root directory of Rural_Infrastructure_Analysis."""
    return Path(__file__).resolve().parent.parent


def load_inhabited_data(cleaned_path: Path | None = None) -> pd.DataFrame:
    """Load cleaned_dataset.csv and filter to the 449 inhabited villages."""
    if cleaned_path is None:
        cleaned_path = get_project_root() / "01_Dataset" / "cleaned_dataset.csv"
    df = pd.read_csv(cleaned_path)
    return df[df["Is_Inhabited"] == 1].copy()


def set_plot_style() -> None:
    """Configure consistent, readable matplotlib/seaborn chart styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def plot_histograms(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create a 2x2 grid of histograms for key demographic, area, distance, and power variables."""
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Simdega District (2009): Key Village Variable Distributions (n = 449 Inhabited Villages)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Total Population
    sns.histplot(df["Total_Population"], bins=25, kde=True, color="#2b6cb0", ax=axes[0, 0])
    axes[0, 0].axvline(df["Total_Population"].median(), color="#c53030", linestyle="--", label=f"Median: {df['Total_Population'].median():.0f}")
    axes[0, 0].set_title("Village Total Population")
    axes[0, 0].set_xlabel("Population (Persons)")
    axes[0, 0].set_ylabel("Number of Villages")
    axes[0, 0].legend()

    # 2. Geographical Area
    sns.histplot(df["Geographical_Area_ha"], bins=25, kde=True, color="#2f855a", ax=axes[0, 1])
    axes[0, 1].axvline(df["Geographical_Area_ha"].median(), color="#c53030", linestyle="--", label=f"Median: {df['Geographical_Area_ha'].median():.0f} ha")
    axes[0, 1].set_title("Village Geographical Area (Hectares)")
    axes[0, 1].set_xlabel("Area (Hectares)")
    axes[0, 1].set_ylabel("Number of Villages")
    axes[0, 1].legend()

    # 3. Distance to Nearest Statutory Town
    sns.histplot(df["Dist_Nearest_Town_km"].dropna(), bins=20, kde=True, color="#d97706", ax=axes[1, 0])
    axes[1, 0].axvline(df["Dist_Nearest_Town_km"].median(), color="#1a202c", linestyle="--", label=f"Median: {df['Dist_Nearest_Town_km'].median():.1f} km")
    axes[1, 0].set_title("Distance to Nearest Statutory Town (Simdega)")
    axes[1, 0].set_xlabel("Distance (km)")
    axes[1, 0].set_ylabel("Number of Villages")
    axes[1, 0].legend()

    # 4. Domestic Power Supply Winter Hours
    sns.histplot(df["Power_Domestic_Winter_Hrs"].dropna(), bins=15, kde=False, color="#6b46c1", ax=axes[1, 1])
    axes[1, 1].set_title("Domestic Power Supply per Day (Winter)")
    axes[1, 1].set_xlabel("Hours per Day (0 = No Domestic Supply)")
    axes[1, 1].set_ylabel("Number of Villages")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "histograms.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_boxplots(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create a 2x2 grid of boxplots comparing distributions across sub-districts and facility status."""
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Simdega District (2009): Spread and Outliers Across Sub-Districts & Health Access",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    order = df.groupby("Sub_District_Name")["Total_Population"].median().sort_values(ascending=False).index

    # 1. Population by Sub-District
    sns.boxplot(data=df, x="Sub_District_Name", y="Total_Population", order=order, palette="Blues_r", hue="Sub_District_Name", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Village Population by Sub-District")
    axes[0, 0].set_xlabel("Sub-District")
    axes[0, 0].set_ylabel("Total Population")
    axes[0, 0].tick_params(axis="x", rotation=35)

    # 2. Distance to District HQ by Sub-District
    sns.boxplot(data=df, x="Sub_District_Name", y="Dist_District_HQ_km", order=order, palette="Greens_r", hue="Sub_District_Name", legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("Distance to District HQ by Sub-District")
    axes[0, 1].set_xlabel("Sub-District")
    axes[0, 1].set_ylabel("Distance (km)")
    axes[0, 1].tick_params(axis="x", rotation=35)

    # 3. Geographical Area by Sub-District
    sns.boxplot(data=df, x="Sub_District_Name", y="Geographical_Area_ha", order=order, palette="Oranges_r", hue="Sub_District_Name", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Geographical Area (ha) by Sub-District")
    axes[1, 0].set_xlabel("Sub-District")
    axes[1, 0].set_ylabel("Area (Hectares)")
    axes[1, 0].tick_params(axis="x", rotation=35)

    # 4. Population vs Primary Health Sub-Centre Availability
    plot_df = df.copy()
    plot_df["PH_Sub_Centre_Label"] = plot_df["Has_PH_Sub_Centre"].map({1: "Available (1)", 0: "Not Available (0)"})
    sns.boxplot(data=plot_df, x="PH_Sub_Centre_Label", y="Total_Population", palette=["#cbd5e0", "#3182ce"], hue="PH_Sub_Centre_Label", legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Population by Primary Health Sub-Centre Presence")
    axes[1, 1].set_xlabel("Primary Health Sub-Centre Status")
    axes[1, 1].set_ylabel("Total Population")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "boxplots.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scatterplots(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create a 2x2 grid of scatterplots showing relationships between village variables."""
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        "Simdega District (2009): Relationships Between Demographics, Area, Distance & Amenities",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    plot_df = df.copy()
    plot_df["Mobile_Label"] = plot_df["Mobile_Phone_Coverage"].map({1: "Available", 0: "Not Available"})
    plot_df["Power_Label"] = plot_df["Power_Domestic"].map({1: "Available", 0: "Not Available"})

    # 1. Population vs Total Households
    sns.scatterplot(data=plot_df, x="Total_Households", y="Total_Population", hue="Power_Label", alpha=0.75, palette={"Available": "#2b6cb0", "Not Available": "#a0aec0"}, ax=axes[0, 0])
    axes[0, 0].set_title("Households vs. Total Population (by Domestic Power)")
    axes[0, 0].set_xlabel("Total Households")
    axes[0, 0].set_ylabel("Total Population")
    axes[0, 0].legend(title="Domestic Power", fontsize=8)

    # 2. Geographical Area vs Total Population
    sns.scatterplot(data=plot_df, x="Geographical_Area_ha", y="Total_Population", hue="Mobile_Label", alpha=0.75, palette={"Available": "#2f855a", "Not Available": "#e53e3e"}, ax=axes[0, 1])
    axes[0, 1].set_title("Geographical Area vs. Population (by Mobile Coverage)")
    axes[0, 1].set_xlabel("Geographical Area (Hectares)")
    axes[0, 1].set_ylabel("Total Population")
    axes[0, 1].legend(title="Mobile Coverage", fontsize=8)

    # 3. Distance to Nearest Town vs Total Population
    sns.scatterplot(data=plot_df, x="Dist_Nearest_Town_km", y="Total_Population", hue="Power_Label", alpha=0.75, palette={"Available": "#805ad5", "Not Available": "#cbd5e0"}, ax=axes[1, 0])
    axes[1, 0].set_title("Distance to Nearest Town vs. Population")
    axes[1, 0].set_xlabel("Distance to Nearest Statutory Town (km)")
    axes[1, 0].set_ylabel("Total Population")
    axes[1, 0].legend(title="Domestic Power", fontsize=8)

    # 4. Net Area Sown vs Irrigated Area
    sns.scatterplot(data=plot_df, x="Net_Area_Sown_ha", y="Irrigated_Area_ha", color="#d97706", alpha=0.7, ax=axes[1, 1])
    axes[1, 1].set_title("Net Area Sown vs. Irrigated Land Area")
    axes[1, 1].set_xlabel("Net Area Sown (Hectares)")
    axes[1, 1].set_ylabel("Irrigated Area (Hectares)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "scatterplots.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create a correlation heatmap of key numeric demographic, distance, land, and amenity variables."""
    set_plot_style()
    cols = [
        "Total_Population",
        "Total_Households",
        "Geographical_Area_ha",
        "ST_Population",
        "Dist_Nearest_Town_km",
        "Dist_Sub_District_HQ_km",
        "Forest_Area_ha",
        "Net_Area_Sown_ha",
        "Irrigated_Area_ha",
        "Govt_Primary_School_Count",
        "Govt_Middle_School",
        "Has_PH_Sub_Centre",
        "Mobile_Phone_Coverage",
        "Power_Domestic",
        "PDS_Shop",
    ]
    labels = [
        "Population",
        "Households",
        "Area (ha)",
        "ST Pop",
        "Dist Town (km)",
        "Dist Block HQ",
        "Forest (ha)",
        "Net Sown (ha)",
        "Irrigated (ha)",
        "Govt Primary #",
        "Govt Middle",
        "PH Sub-Centre",
        "Mobile Cov.",
        "Domestic Power",
        "PDS Shop",
    ]
    corr = df[cols].astype(float).corr()
    corr.index = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(12, 9.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title(
        "Correlation Heatmap of Demographic, Geographic & Infrastructure Indicators (Simdega, 2009)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    out_path = output_dir / "correlation_heatmap.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations(output_dir: Path | None = None) -> list[Path]:
    """Generate all four required EDA visualizations and return their paths."""
    if output_dir is None:
        output_dir = get_project_root() / "04_Visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_inhabited_data()
    return [
        plot_histograms(df, output_dir),
        plot_boxplots(df, output_dir),
        plot_scatterplots(df, output_dir),
        plot_correlation_heatmap(df, output_dir),
    ]


if __name__ == "__main__":
    paths = generate_all_visualizations()
    for p in paths:
        print(f"Saved visualization: {p}")
