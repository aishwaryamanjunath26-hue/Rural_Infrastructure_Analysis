"""
data_preprocessing.py
---------------------
Beginner-friendly data preprocessing script for the Rural Infrastructure Analysis
mini-project (Simdega District, Jharkhand — Reference Year 2009).

Rules followed:
1. Never modify the original raw CSV file.
2. Convert Census status codes (1 = Available, 2 = Not Available) carefully to (1 / 0).
3. Handle '.' placeholders in distance columns and leading apostrophes in ID codes.
4. Preserve uninhabited villages with an explicit `Is_Inhabited` flag so counts match
   all 450 villages in the district while allowing easy filtering of the 449 inhabited ones.
"""

from pathlib import Path
import pandas as pd
import numpy as np


RAW_FILENAME = "DCHB_Village_Amenities-JHARKHAND-Simdega-367.csv"


def get_project_root() -> Path:
    """Return the root folder of the Rural_Infrastructure_Analysis project."""
    return Path(__file__).resolve().parent.parent


def load_raw_dataset(raw_path: Path | None = None) -> pd.DataFrame:
    """Load the original raw CSV dataset without altering it."""
    if raw_path is None:
        raw_path = get_project_root() / "01_Dataset" / RAW_FILENAME
    return pd.read_csv(raw_path, low_memory=False)


def _decode_status(series: pd.Series) -> pd.Series:
    """
    Convert Census Status A(1)/NA(2) values to binary:
      1.0 -> 1 (Available)
      2.0 -> 0 (Not Available)
      NaN -> NaN (e.g., uninhabited village)
    """
    mapping = {1.0: 1, 2.0: 0, 1: 1, 2: 0}
    return series.map(mapping).astype("Int64")


def _clean_code(series: pd.Series) -> pd.Series:
    """Remove leading Excel apostrophe (e.g., '376531 -> 376531) from ID columns."""
    return series.astype(str).str.lstrip("'").str.strip()


def clean_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize key columns from the Simdega District DCHB Village Amenities dataset.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw dataframe loaded from 01_Dataset/DCHB_Village_Amenities-JHARKHAND-Simdega-367.csv.

    Returns
    -------
    pd.DataFrame
        Cleaned, beginner-friendly dataframe ready for statistical analysis, EDA, and modeling.
    """
    # Strip extra spaces from raw column names for reliable lookup
    df = df_raw.copy()
    df.columns = [" ".join(c.split()) for c in df.columns]

    # Remove exact duplicate rows if any exist
    df = df.drop_duplicates().reset_index(drop=True)

    cleaned = pd.DataFrame()

    # 1. Administrative identifiers & metadata
    cleaned["State_Code"] = _clean_code(df["State Code"])
    cleaned["State_Name"] = df["State Name"].str.strip()
    cleaned["District_Code"] = _clean_code(df["District Code"])
    cleaned["District_Name"] = df["District Name"].str.strip()
    cleaned["Sub_District_Code"] = _clean_code(df["Sub District Code"])
    cleaned["Sub_District_Name"] = df["Sub District Name"].str.strip()
    cleaned["Village_Code"] = _clean_code(df["Village Code"])
    cleaned["Village_Name"] = df["Village Name"].str.strip()
    cleaned["CD_Block_Name"] = df["CD Block Name"].str.strip()
    cleaned["Reference_Year"] = df["Reference Year"].astype(int)

    # Flag whether the village has population > 0
    cleaned["Is_Inhabited"] = (df["Total Population of Village"] > 0).astype(int)

    # 2. Connectivity distances (replace '.' placeholders with NaN)
    cleaned["Dist_Sub_District_HQ_km"] = pd.to_numeric(
        df["Sub District Head Quarter (Distance in km)"], errors="coerce"
    )
    cleaned["Dist_District_HQ_km"] = pd.to_numeric(
        df["District Head Quarter (Distance in km)"], errors="coerce"
    )
    cleaned["Dist_Nearest_Town_km"] = pd.to_numeric(
        df["Nearest Statutory Town (Distance in km)"], errors="coerce"
    )

    # 3. Demographic & area features
    cleaned["Geographical_Area_ha"] = pd.to_numeric(
        df["Total Geographical Area (in Hectares)"], errors="coerce"
    )
    cleaned["Total_Households"] = pd.to_numeric(
        df["Total Households"], errors="coerce"
    ).astype("Int64")
    cleaned["Total_Population"] = pd.to_numeric(
        df["Total Population of Village"], errors="coerce"
    ).astype("Int64")
    cleaned["Male_Population"] = pd.to_numeric(
        df["Total Male Population of Village"], errors="coerce"
    ).astype("Int64")
    cleaned["Female_Population"] = pd.to_numeric(
        df["Total Female Population of Village"], errors="coerce"
    ).astype("Int64")
    cleaned["SC_Population"] = pd.to_numeric(
        df["Total Scheduled Castes Population of Village"], errors="coerce"
    ).astype("Int64")
    cleaned["ST_Population"] = pd.to_numeric(
        df["Total Scheduled Tribes Population of Village"], errors="coerce"
    ).astype("Int64")

    # 4. Education facilities (1 = Available, 0 = Not Available)
    cleaned["Govt_Primary_School"] = _decode_status(
        df["Govt Primary School (Status A(1)/NA(2))"]
    )
    cleaned["Govt_Primary_School_Count"] = pd.to_numeric(
        df["Govt Primary School (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Private_Primary_School"] = _decode_status(
        df["Private Primary School (Status A(1)/NA(2))"]
    )
    cleaned["Govt_Middle_School"] = _decode_status(
        df["Govt Middle School (Status A(1)/NA(2))"]
    )
    cleaned["Govt_Middle_School_Count"] = pd.to_numeric(
        df["Govt Middle School (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Govt_Secondary_School"] = _decode_status(
        df["Govt Secondary School (Status A(1)/NA(2))"]
    )
    cleaned["Private_Secondary_School"] = _decode_status(
        df["Private Secondary School (Status A(1)/NA(2))"]
    )
    cleaned["Govt_Senior_Secondary_School"] = _decode_status(
        df["Govt Senior Secondary School (Status A(1)/NA(2))"]
    )

    # 5. Healthcare & nutrition facilities
    cleaned["PHC_Count"] = pd.to_numeric(
        df["Primary Health Centre (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["PH_Sub_Centre_Count"] = pd.to_numeric(
        df["Primary Health Sub Centre (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Has_PH_Sub_Centre"] = (
        cleaned["PH_Sub_Centre_Count"].fillna(0) > 0
    ).astype("Int64")
    cleaned.loc[cleaned["Is_Inhabited"] == 0, "Has_PH_Sub_Centre"] = pd.NA

    cleaned["Maternity_Child_Centre_Count"] = pd.to_numeric(
        df["Maternity And Child Welfare Centre (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Allopathic_Hospital_Count"] = pd.to_numeric(
        df["Hospital Allopathic (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Dispensary_Count"] = pd.to_numeric(
        df["Dispensary (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Mobile_Health_Clinic_Count"] = pd.to_numeric(
        df["Mobile Health Clinic (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Family_Welfare_Centre_Count"] = pd.to_numeric(
        df["Family Welfare Centre (Numbers)"], errors="coerce"
    ).astype("Int64")
    cleaned["Anganwadi_Centre"] = _decode_status(
        df["Nutritional Centres-Anganwadi Centre (Status A(1)/NA(2))"]
    )
    cleaned["ASHA_Available"] = _decode_status(df["ASHA (Status A(1)/NA(2))"])

    # 6. Drinking water & sanitation
    cleaned["Tap_Water_Treated"] = _decode_status(
        df["Tap Water-Treated (Status A(1)/NA(2))"]
    )
    cleaned["Hand_Pump"] = _decode_status(df["Hand Pump (Status A(1)/NA(2))"])
    cleaned["Tube_Well_Borehole"] = _decode_status(
        df["Tube Wells/Borehole (Status A(1)/NA(2))"]
    )
    cleaned["Uncovered_Well"] = _decode_status(
        df["Uncovered Well (Status A(1)/NA(2))"]
    )
    cleaned["Closed_Drainage"] = _decode_status(
        df["Closed Drainage (Status A(1)/NA(2))"]
    )
    cleaned["Open_Drainage"] = _decode_status(df["Open Drainage (Status A(1)/NA(2))"])
    cleaned["No_Drainage"] = _decode_status(df["No Drainage (Status A(1)/NA(2))"])
    cleaned["Total_Sanitation_Campaign"] = _decode_status(
        df["Is the Area Covered under Total Sanitation Campaign (TSC)? (Status A(1)/NA(2))"]
    )

    # 7. Communication, transport & roads
    cleaned["Post_Office"] = _decode_status(df["Post Office (Status A(1)/NA(2))"])
    cleaned["Telephone_Landline"] = _decode_status(
        df["Telephone (landlines) (Status A(1)/NA(2))"]
    )
    cleaned["Mobile_Phone_Coverage"] = _decode_status(
        df["Mobile Phone Coverage (Status A(1)/NA(2))"]
    )
    cleaned["Internet_CSC"] = _decode_status(
        df["Internet Cafes / Common Service Centre (CSC) (Status A(1)/NA(2))"]
    )
    cleaned["Public_Bus_Service"] = _decode_status(
        df["Public Bus Service (Status A(1)/NA(2))"]
    )
    cleaned["Private_Bus_Service"] = _decode_status(
        df["Private Bus Service (Status A(1)/NA(2))"]
    )
    cleaned["Railway_Station"] = _decode_status(
        df["Railway Station (Status A(1)/NA(2))"]
    )
    cleaned["Black_Topped_Pucca_Road"] = _decode_status(
        df["Black Topped (pucca) Road (Status A(1)/NA(2))"]
    )
    cleaned["All_Weather_Road"] = _decode_status(
        df["All Weather Road (Status A(1)/NA(2))"]
    )

    # 8. Banking, markets & social infrastructure
    cleaned["Commercial_Bank"] = _decode_status(
        df["Commercial Bank (Status A(1)/NA(2))"]
    )
    cleaned["ATM"] = _decode_status(df["ATM (Status A(1)/NA(2))"])
    cleaned["PDS_Shop"] = _decode_status(
        df["Public Distribution System (PDS) Shop (Status A(1)/NA(2))"]
    )
    cleaned["Weekly_Haat"] = _decode_status(df["Weekly Haat (Status A(1)/NA(2))"])
    cleaned["SHG_Available"] = _decode_status(
        df["Self - Help Group (SHG) (Status A(1)/NA(2))"]
    )

    # 9. Power supply
    cleaned["Power_Domestic"] = _decode_status(
        df["Power Supply For Domestic Use (Status A(1)/NA(2))"]
    )
    cleaned["Power_Domestic_Summer_Hrs"] = pd.to_numeric(
        df["Power Supply For Domestic Use Summer (April-Sept.) per day (in Hours)"],
        errors="coerce",
    )
    cleaned["Power_Domestic_Winter_Hrs"] = pd.to_numeric(
        df["Power Supply For Domestic Use Winter (Oct.-March) per day (in Hours)"],
        errors="coerce",
    )
    cleaned["Power_Agriculture"] = _decode_status(
        df["Power Supply For Agriculture Use (Status A(1)/NA(2))"]
    )
    cleaned["Power_Commercial"] = _decode_status(
        df["Power Supply For Commercial Use (Status A(1)/NA(2))"]
    )
    cleaned["Power_All_Users"] = _decode_status(
        df["Power Supply For All Users (Status A(1)/NA(2))"]
    )

    # 10. Land use (in Hectares)
    cleaned["Forest_Area_ha"] = pd.to_numeric(
        df["Forest Area (in Hectares)"], errors="coerce"
    )
    cleaned["Non_Agri_Area_ha"] = pd.to_numeric(
        df["Area under Non-Agricultural Uses (in Hectares)"], errors="coerce"
    )
    cleaned["Barren_Uncultivable_Area_ha"] = pd.to_numeric(
        df["Barren & Un-cultivable Land Area (in Hectares)"], errors="coerce"
    )
    cleaned["Culturable_Waste_Area_ha"] = pd.to_numeric(
        df["Culturable Waste Land Area (in Hectares)"], errors="coerce"
    )
    cleaned["Net_Area_Sown_ha"] = pd.to_numeric(
        df["Net Area Sown (in Hectares)"], errors="coerce"
    )
    cleaned["Unirrigated_Area_ha"] = pd.to_numeric(
        df["Total Unirrigated Land Area (in Hectares)"], errors="coerce"
    )
    cleaned["Irrigated_Area_ha"] = pd.to_numeric(
        df["Area Irrigated by Source (in Hectares)"], errors="coerce"
    )

    return cleaned


def save_cleaned_dataset(output_path: Path | None = None) -> pd.DataFrame:
    """Run full cleaning pipeline and save cleaned_dataset.csv."""
    if output_path is None:
        output_path = get_project_root() / "01_Dataset" / "cleaned_dataset.csv"
    raw_df = load_raw_dataset()
    cleaned_df = clean_dataset(raw_df)
    cleaned_df.to_csv(output_path, index=False)
    return cleaned_df


if __name__ == "__main__":
    df_out = save_cleaned_dataset()
    print(f"Cleaned dataset saved successfully: {df_out.shape[0]} rows, {df_out.shape[1]} columns.")
    print(f"Inhabited villages: {(df_out['Is_Inhabited'] == 1).sum()}, Uninhabited: {(df_out['Is_Inhabited'] == 0).sum()}")
