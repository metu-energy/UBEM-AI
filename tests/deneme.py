
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd

# Create the DataFrame with correlation data
df = pd.DataFrame({
    'Scenario': ['Baseline', 'Baseline', 'Baseline', 'Baseline', 'Baseline', 'Baseline',
                 'Modified 1', 'Modified 1', 'Modified 1', 'Modified 1', 'Modified 1', 'Modified 1',
                 'Modified 2', 'Modified 2'],
    'Variable1': ['2067_heat', '2067_heat', 'uWindow', 'uWindow', 'SHGCWindow', 'SHGCWindow',
                  '2067_heat', '2067_heat', 'uWindow', 'uWindow', 'SHGCWindow', 'SHGCWindow',
                  '2067_heat', 'uWindow'],
    'Variable2': ['uWindow', 'SHGCWindow', '2067_heat', 'SHGCWindow', '2067_heat', 'uWindow',
                  'uWindow', 'SHGCWindow', '2067_heat', 'SHGCWindow', '2067_heat', 'uWindow',
                  'uWindow', '2067_heat'],
    'Correlation': [0.1104, -0.1491, 0.1104, -0.0065, -0.1491, -0.0065,
                    0.0356, -0.1398, 0.0356, 0.0730, -0.1398, 0.0730,
                    0.1126, 0.1126],
    'Method': ['Pearson'] * 14,
    'Significance': ['very_high', 'very_high', 'very_high', 'not_significant', 'very_high', 'not_significant',
                     'high', 'very_high', 'high', 'very_high', 'very_high', 'very_high',
                     'very_high', 'very_high'],
    'P_Value': [0.0000, 0.0000, 0.0000, np.nan, 0.0000, np.nan,
                0.0042, 0.0000, 0.0042, 0.0000, 0.0000, 0.0000,
                0.0000, 0.0000]
})

print("DataFrame created successfully!")
print(f"Shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())










# --- Theme and Color Configuration ---
THEME_COLORS = {
    'primary_gradient': ['#FF8E53', '#FFB88C', '#FFD4B3', '#FFF8DC', '#E6F7FF', '#B3E5FC', '#4ECDC4', '#26A69A', '#66BB6A', '#FF7043', '#FFEB3B', '#1DE9B6'],
    'scenario_colors': {'Baseline': '#FF8E53', 'Modified': '#4ECDC4', 'Modified 1': '#4ECDC4', 'Modified 2': '#FFEB3B', 'Modified 3': '#66BB6A', 'Modified 4': '#FF7043', 'Current Data': '#FFD93D', 'Original': '#FFB88C'},
    'time_series_colors': ['#FF6B6B', '#FF8E53', '#FFB88C', '#FFD93D', '#96CEB4', '#7FCDCD', '#4ECDC4', '#41B6C4', '#2C7FB8', '#45B7D1', '#253494', '#6A4C93', '#9B59B6'],
    'background': '#FAFBFC',
    'text_primary': '#2C3E50',
    'text_secondary': '#7F8C8D',
    'grid_color': '#E8EAED',
    'highlight_color': '#FF6B6B'
}
color_map = {}

# --- Data Preparation for Heatmap ---
# The user wants to see a correlation matrix, which requires pivoting the long-form data.
# Since there are multiple scenarios, we will create a subplot for each scenario's matrix.

# Get unique scenarios and variables to build the matrices
scenarios = np.unique(df['Scenario'])
num_scenarios = len(scenarios)

# Find all unique variables to ensure matrices are square and comparable
all_vars = np.unique(df[['Variable1', 'Variable2']].values.ravel('K'))

# --- Visualization ---
# Create subplots, one for each scenario
fig = make_subplots(
    rows=1,
    cols=num_scenarios,
    subplot_titles=[f'{s}' for s in scenarios],
    shared_yaxes=True
)

# Loop through each scenario to create and add its heatmap
for i, scenario in enumerate(scenarios):
    # Filter data for the current scenario
    scenario_df = df[df['Scenario'] == scenario]

    # Pivot the data to create the correlation matrix
    # We use reindex to ensure all variables are present and the matrix is square
    pivot_table = scenario_df.pivot(index='Variable1', columns='Variable2', values='Correlation')
    # Reindex to create a full square matrix
    corr_matrix = pivot_table.reindex(index=all_vars, columns=all_vars)

    # A correlation matrix is symmetric. Fill NaN values from the symmetric counterpart.
    corr_matrix = corr_matrix.fillna(corr_matrix.T)

    # The correlation of a variable with itself is 1. Fill the diagonal.
    np.fill_diagonal(corr_matrix.values, 1.0)

    # Add the heatmap trace to the corresponding subplot
    fig.add_trace(
        go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu_r',  # Red-Blue diverging scale is ideal for correlations
            zmin=-1,
            zmax=1,
            text=corr_matrix.values,
            texttemplate="%{text:.2f}",
            textfont={"size":10, "color":'#FFFFFF'},
            hoverongaps=False,
            colorbar=dict(
                title='Correlation',
                titleside='right',
                len=0.75,
                y=0.5
            ) if i == num_scenarios - 1 else None # Show colorbar only for the last plot
        ),
        row=1,
        col=i + 1
    )

# --- Layout and Styling ---
fig.update_layout(
    title_text='Correlation Matrix Comparison Across Scenarios',
    title_x=0.5,
    height=600,
    width=400 * num_scenarios, # Adjust width based on number of scenarios
    showlegend=False,
    plot_bgcolor=THEME_COLORS['background'],
    paper_bgcolor=THEME_COLORS['background'],
    font=dict(
        color=THEME_COLORS['text_primary'],
        family="Arial, sans-serif"
    ),
    margin=dict(l=80, r=80, t=100, b=80)
)

# Improve axis labels for readability
fig.update_xaxes(tickangle=45)
fig.update_yaxes(tickfont=dict(size=10))

fig.show()
