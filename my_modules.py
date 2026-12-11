import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import seaborn as sns
import math
from enum import auto
from sklearn.ensemble import IsolationForest
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    """Load battery timeseries data from a Parquet file.

    Args:
        filepath (str): Path to the Parquet file.

    Returns:
        pandas.DataFrame: Loaded DataFrame containing battery timeseries data.

    Raises:
        ValueError: If there is an error reading the Parquet file.
    """
    try:
        return pd.read_parquet(filepath, engine='pyarrow')
    except Exception as e:
        raise ValueError(f"Error reading Parquet file: {e}")



def plot_current_analysis(df_wa, cell_index):
    """Plot current analysis for a specific cell, highlighting anomalies.

    This function creates two scatter plots:
    1. Current vs. Voltage, highlighting low (< 2V) and high (> 4.6V) voltage anomalies.
    2. Current vs. Internal Resistance, highlighting zero resistance anomalies.
    It also prints a summary of anomalies for the specified cell.

    Args:
        df_wa (pandas.DataFrame): DataFrame containing battery data with columns
            'cell_index', 'current', 'voltage', 'cycle_index', 'internal_resistance',
            'low_voltage', 'high_voltage', and 'zero_resistance'.
        cell_index (str): The cell index to analyze (e.g., '2017-05-12_5_4C-50per_3C_CH13').

    Returns:
        None: Displays the plots and prints the anomaly summary.
    """
    # Check if the cell_index exists in the DataFrame
    if cell_index not in df_wa['cell_index'].unique():
        print(f"Error: Cell index '{cell_index}' not found in the dataset.")
        return

    # Filter data for the specified cell
    cell_data = df_wa[df_wa['cell_index'] == cell_index]

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot 1: Current vs. Voltage
    scatter1 = ax1.scatter(
        cell_data['current'],
        cell_data['voltage'],
        c=cell_data['cycle_index'],
        cmap='viridis',
        alpha=0.6,
        s=30
    )

    # Highlight anomalies in Current vs. Voltage
    low_volt_data = cell_data[cell_data['low_voltage']]
    if not low_volt_data.empty:
        ax1.scatter(
            low_volt_data['current'],
            low_volt_data['voltage'],
            color='red',
            marker='o',
            label='Voltage < 2V',
            s=50,
            alpha=0.8
        )

    high_volt_data = cell_data[cell_data['high_voltage']]
    if not high_volt_data.empty:
        ax1.scatter(
            high_volt_data['current'],
            high_volt_data['voltage'],
            color='blue',
            marker='^',
            label='Voltage > 4.6V',
            s=50,
            alpha=0.8
        )

    ax1.set_title(f"{cell_index}\nCurrent vs. Voltage")
    ax1.set_xlabel("Current (A)")
    ax1.set_ylabel("Voltage (V)")
    ax1.legend()
    fig.colorbar(scatter1, ax=ax1, label='Cycle Index')

    # Plot 2: Current vs. Internal Resistance
    scatter2 = ax2.scatter(
        cell_data['current'],
        cell_data['internal_resistance'],
        c=cell_data['cycle_index'],
        cmap='viridis',
        alpha=0.6,
        s=30
    )

    zero_res_data = cell_data[cell_data['zero_resistance']]
    if not zero_res_data.empty:
        ax2.scatter(
            zero_res_data['current'],
            zero_res_data['internal_resistance'],
            color='black',
            marker='x',
            label='Zero Resistance',
            s=50,
            alpha=0.8
        )

    ax2.set_title(f"{cell_index}\nCurrent vs. Internal Resistance")
    ax2.set_xlabel("Current (A)")
    ax2.set_ylabel("Internal Resistance (Ohms)")
    ax2.legend()
    fig.colorbar(scatter2, ax=ax2, label='Cycle Index')

    # Adjust layout and display the plot
    plt.tight_layout()
    plt.show()

    # Print anomaly summary for this cell
    anomaly_counts = cell_data[['zero_resistance', 'low_voltage', 'high_voltage']].sum()
    print(f"\nAnomaly Summary for {cell_index}:")
    print(anomaly_counts)


def detect_anomalies(cell_data):
    """Detect anomalies in battery timeseries data using multiple methods.

    This function applies three anomaly detection methods:
        1. Interquartile Range (IQR) filtering on individual features.
        2. Isolation Forest on scaled features.
        3. MiniBatchKMeans clustering, flagging points far from cluster centers.
    The results are combined into a single 'is_anomaly' column.

    Args:
        cell_data (pandas.DataFrame): DataFrame containing battery data with columns
            'voltage', 'discharge_capacity', 'current', 'cycle_index',
            'internal_resistance', and 'temperature'.

    Returns:
        pandas.DataFrame: DataFrame with additional columns:
            - 'iqr_anomaly': 1 if flagged by IQR, 0 otherwise.
            - 'iso_anomaly': 1 if flagged by Isolation Forest, 0 otherwise.
            - 'cluster_anomaly': 1 if flagged by KMeans, 0 otherwise.
            - 'is_anomaly': 1 if flagged by any method, 0 otherwise.
    """
    result = cell_data.copy()
    
    features = result[['voltage', 'discharge_capacity', 'current', 'cycle_index', 
                       'internal_resistance', 'temperature']]
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    # IQR-based filtering
    Q1 = features.quantile(0.25)
    Q3 = features.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    iqr_anomalies = ((features < lower_bound) | (features > upper_bound)).any(axis=1).astype(int)
    result['iqr_anomaly'] = iqr_anomalies

    # Isolation Forest
    iso_forest = IsolationForest(contamination=0.06, random_state=42)
    iso_pred = iso_forest.fit_predict(X)
    result['iso_anomaly'] = np.where(iso_pred == -1, 1, 0)

    # MiniBatchKMeans
    mbk = MiniBatchKMeans(n_clusters=8, random_state=42)
    clusters = mbk.fit_predict(X)
    dists = np.linalg.norm(X - mbk.cluster_centers_[clusters], axis=1)
    thresh = np.percentile(dists, 94)
    result['cluster_anomaly'] = (dists > thresh).astype(int)

    # Combine anomaly flags
    result['is_anomaly'] = result[['iqr_anomaly', 'iso_anomaly', 'cluster_anomaly']].max(axis=1)

    return result


def remove_anomalies(df_with_anomalies):
    """Remove rows flagged as anomalies from the DataFrame.

    Args:
        df_with_anomalies (pandas.DataFrame): DataFrame containing an 'is_anomaly' column
            where 1 indicates an anomaly and 0 indicates a normal row.

    Returns:
        pandas.DataFrame: DataFrame with rows where 'is_anomaly' == 1 removed.
    """
    return df_with_anomalies[df_with_anomalies['is_anomaly'] != 1]