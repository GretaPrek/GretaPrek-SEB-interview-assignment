import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc


def calculate_stats_by_year(df, year_col, value_cols, agg_funcs=['mean', 'median']):
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    
    stats_df = df.groupby(year_col)[value_cols].agg(agg_funcs).round(2)
    
    stats_df.columns = [f'{col}_{func}' for col, func in stats_df.columns]
    stats_df = stats_df.reset_index()
    
    return stats_df


def plot_trend_over_time(df_stats, year_col, value_cols, title, ylabel, 
                         figsize=(8, 5), colors=None, markers=None, 
                         ylim=None, percentage=False):
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    
    if colors is None:
        colors = ['steelblue', 'green', 'orange', 'red', 'purple']
    if markers is None:
        markers = ['o', 's', '^', 'd', 'v']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for i, col in enumerate(value_cols):
        if col in df_stats.columns:
            values = df_stats[col] * 100 if percentage else df_stats[col]
            if '_' in col:
                parts = col.split('_')
                if parts[-1] in ['mean', 'median', 'min', 'max']:
                    label = parts[-1].title()
                else:
                    label = col.replace('_', ' ').title()
            else:
                label = col.replace('_', ' ').title()
            ax.plot(df_stats[year_col], values, 
                   marker=markers[i % len(markers)], 
                   linewidth=2, 
                   markersize=8, 
                   label=label, 
                   color=colors[i % len(colors)])
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks(df_stats[year_col])
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    if ylim:
        ax.set_ylim(ylim)
    elif percentage:
        ax.set_ylim(bottom=0, top=100)
    else:
        ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    return fig, ax


def plot_multi_trend_subplots(df_stats, year_col, plot_configs, figsize=(15, 5)):
    n_plots = len(plot_configs)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    default_colors = ['steelblue', 'green', 'orange', 'red', 'purple']
    default_markers = ['o', 's', '^', 'd', 'v']
    
    for idx, config in enumerate(plot_configs):
        ax = axes[idx]
        value_cols = config['value_cols']
        title = config['title']
        ylabel = config['ylabel']
        colors = config.get('colors', default_colors)
        markers = config.get('markers', default_markers)
        
        for i, col in enumerate(value_cols):
            if col in df_stats.columns:
                if '_' in col:
                    parts = col.split('_')
                    if parts[-1] in ['mean', 'median', 'min', 'max']:
                        label = parts[-1].title()
                    else:
                        label = col.replace('_', ' ').title()
                else:
                    label = col.replace('_', ' ').title()
                ax.plot(df_stats[year_col], df_stats[col],
                       marker=markers[i % len(markers)],
                       linewidth=2,
                       markersize=8,
                       label=label,
                       color=colors[i % len(colors)])
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xticks(df_stats[year_col])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, axes


def plot_portfolio_metrics(df_portfolio, year_col='YEAR', figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax2 = ax.twinx()
    
    clients_col = 'Unique_Clients' if 'Unique_Clients' in df_portfolio.columns else 'Unique_Persons'
    line1 = ax.plot(df_portfolio[year_col], df_portfolio[clients_col], 
                   marker='o', linewidth=2, markersize=8, color='steelblue', label='Unique Clients')
    
    line2 = ax.plot(df_portfolio[year_col], df_portfolio['Unique_Contracts'], 
                   marker='s', linewidth=2, markersize=8, color='green', label='Unique Contracts')
    
    line3 = ax2.plot(df_portfolio[year_col], df_portfolio['Default_Rate'] * 100, 
                     marker='d', linewidth=2, markersize=8, color='red', label='Default Rate')
    
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Number of Unique Clients / Contracts', fontsize=12, color='steelblue')
    ax.tick_params(axis='y', labelcolor='steelblue')
    ax.set_xticks(df_portfolio[year_col])
    
    ax2.set_ylabel('Default Rate (%)', fontsize=12, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(bottom=0)
    
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper right', fontsize=10)
    
    ax.set_title('Portfolio Metrics Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, ax, ax2


def replicate_pd_estimate(df_scoring, df_obligor, df_arrangement, par_model, print_results=True):
    # Create raw master dataframe without any data modifications
    df_master_raw = df_scoring.merge(df_obligor, on=['IP_ID', 'YEAR'], how='left')
    df_master_raw = df_master_raw.merge(df_arrangement, on=['AR_ID', 'YEAR'], how='left')
    
    if print_results:
        print(f"Raw master dataset shape: {df_master_raw.shape}")
    
    model_params = {}
    for _, row in par_model.iterrows():
        var_name = row['VARIABLE']
        model_params[var_name] = {
            'MEAN': row['MEAN'],
            'ST.DEV': row['ST.DEV'],
            'MIN': row['MIN'],
            'MAX': row['MAX'],
            'MISSING_VALUE': row['MISSING_VALUE'],
            'ESTIMATE': row['ESTIMATE']
        }
    
    intercept = model_params['INTERCEPT']['ESTIMATE']
    if print_results:
        print(f"Intercept: {intercept}")
    
    def standardize_variable(value, var_name):
        params = model_params[var_name]
        if pd.isna(value):
            value = params['MISSING_VALUE']
        if not pd.isna(params['MIN']):
            value = max(value, params['MIN'])
        if not pd.isna(params['MAX']):
            value = min(value, params['MAX'])
        if not pd.isna(params['MEAN']) and not pd.isna(params['ST.DEV']):
            standardized = (value - params['MEAN']) / params['ST.DEV']
        else:
            standardized = value
        return standardized
    
    df_master_raw['AGE_std'] = df_master_raw['AGE'].apply(lambda x: standardize_variable(x, 'AGE'))
    df_master_raw['DEBT_RATIO_std'] = df_master_raw['DEBT_RATIO'].apply(lambda x: standardize_variable(x, 'DEBT_RATIO'))
    df_master_raw['MAX_DPD_std'] = df_master_raw['DPD'].apply(lambda x: standardize_variable(x, 'MAX_DPD'))
    df_master_raw['MIN_M_LAST_DPD_std'] = df_master_raw['M_LAST_DPD'].apply(lambda x: standardize_variable(x, 'MIN_M_LAST_DPD'))
    
    df_master_raw['EDUCATION_1'] = (df_master_raw['EDUCATION'] == 1).astype(int)
    df_master_raw['EDUCATION_2'] = (df_master_raw['EDUCATION'] == 2).astype(int)
    df_master_raw['EDUCATION_3'] = (df_master_raw['EDUCATION'] == 3).astype(int)
    
    df_master_raw.loc[df_master_raw['EDUCATION'].isna(), 'EDUCATION_1'] = 1
    df_master_raw.loc[df_master_raw['EDUCATION'].isna(), 'EDUCATION_2'] = 0
    df_master_raw.loc[df_master_raw['EDUCATION'].isna(), 'EDUCATION_3'] = 0
    
    df_master_raw['LOGIT_PD'] = (
        intercept +
        model_params['AGE']['ESTIMATE'] * df_master_raw['AGE_std'] +
        model_params['EDUCATION_1']['ESTIMATE'] * df_master_raw['EDUCATION_1'] +
        model_params['EDUCATION_2']['ESTIMATE'] * df_master_raw['EDUCATION_2'] +
        model_params['EDUCATION_3']['ESTIMATE'] * df_master_raw['EDUCATION_3'] +
        model_params['DEBT_RATIO']['ESTIMATE'] * df_master_raw['DEBT_RATIO_std'] +
        model_params['MAX_DPD']['ESTIMATE'] * df_master_raw['MAX_DPD_std'] +
        model_params['MIN_M_LAST_DPD']['ESTIMATE'] * df_master_raw['MIN_M_LAST_DPD_std']
    )
    
    df_master_raw['PD_REPLICATED'] = 1 / (1 + np.exp(-df_master_raw['LOGIT_PD']))
    
    pd_numeric_raw = pd.to_numeric(df_master_raw['PD'], errors='coerce')
    df_master_raw['PD_DIFF'] = abs(pd_numeric_raw - df_master_raw['PD_REPLICATED'])
    mae_raw = df_master_raw['PD_DIFF'].mean()
    max_diff_raw = df_master_raw['PD_DIFF'].max()
    
    if print_results:
        print(f"Raw data PD replication - MAE: {mae_raw:.2e}, Max diff: {max_diff_raw:.2e}, Mean PD original: {pd_numeric_raw.mean():.2e}, Mean PD replicated: {df_master_raw['PD_REPLICATED'].mean():.2e}")
        print(f"Raw data PD replication {'successful' if mae_raw < 1e-6 else f'MAE: {mae_raw:.2e}'}")
    
    return df_master_raw


def extract_model_params(par_model):
    model_params = {}
    for _, row in par_model.iterrows():
        var_name = row['VARIABLE']
        model_params[var_name] = {
            'MEAN': row['MEAN'],
            'ST.DEV': row['ST.DEV'],
            'MIN': row['MIN'],
            'MAX': row['MAX'],
            'MISSING_VALUE': row['MISSING_VALUE'],
            'ESTIMATE': row['ESTIMATE']
        }
    
    intercept = model_params['INTERCEPT']['ESTIMATE']
    return model_params, intercept


def find_worst_case_contract(df_master_raw):
    worst_idx = df_master_raw['PD_DIFF'].idxmax()
    worst_contract = df_master_raw.loc[worst_idx].copy()
    
    print("=" * 80)
    print("STEP 1: WORST-CASE CONTRACT ANALYSIS")
    print("=" * 80)
    print(f"\nContract Index: {worst_idx}")
    print(f"Original PD: {worst_contract['PD']}")
    print(f"Replicated PD: {worst_contract['PD_REPLICATED']:.6e}")
    print(f"Difference: {worst_contract['PD_DIFF']:.6e}")
    print(f"Max Difference: {df_master_raw['PD_DIFF'].max():.6e}")
    
    print("\nRaw Input Values:")
    print(f"  AGE: {worst_contract['AGE']}")
    print(f"  EDUCATION: {worst_contract['EDUCATION']}")
    print(f"  DEBT_RATIO: {worst_contract['DEBT_RATIO']}")
    print(f"  DPD: {worst_contract['DPD']}")
    print(f"  M_LAST_DPD: {worst_contract['M_LAST_DPD']}")
    
    return worst_idx, worst_contract


def verify_model_parameters(model_params, intercept):
    print("\n" + "=" * 80)
    print("STEP 2: MODEL PARAMETERS VERIFICATION")
    print("=" * 80)
    print(f"\nIntercept: {intercept}")
    
    table_data = []
    for var in ['AGE', 'EDUCATION_1', 'EDUCATION_2', 'EDUCATION_3', 'DEBT_RATIO', 'MAX_DPD', 'MIN_M_LAST_DPD']:
        if var in model_params:
            params = model_params[var]
            table_data.append({
                'Variable': var,
                'ESTIMATE (β)': params['ESTIMATE'],
                'MEAN': params['MEAN'],
                'ST.DEV': params['ST.DEV'],
                'MIN': params['MIN'],
                'MAX': params['MAX'],
                'MISSING_VALUE': params['MISSING_VALUE']
            })
    
    df_params = pd.DataFrame(table_data)
    print("\n" + df_params.to_string(index=False))


def verify_standardization(worst_contract, model_params, df_master_raw):
    print("\n" + "=" * 80)
    print("STEP 3: STANDARDIZATION VERIFICATION")
    print("=" * 80)
    
    print("\nData Types Check:")
    print(f"  AGE type: {df_master_raw['AGE'].dtype}")
    print(f"  DEBT_RATIO type: {df_master_raw['DEBT_RATIO'].dtype}")
    print(f"  DPD type: {df_master_raw['DPD'].dtype}")
    print(f"  M_LAST_DPD type: {df_master_raw['M_LAST_DPD'].dtype}")
    
    print("\nManual Standardization Check for AGE:")
    age_raw = worst_contract['AGE']
    age_params = model_params['AGE']
    print(f"  Raw AGE: {age_raw}")
    print(f"  Is NA? {pd.isna(age_raw)}")
    
    if pd.isna(age_raw):
        age_after_missing = age_params['MISSING_VALUE']
        print(f"  After missing value imputation: {age_after_missing}")
        age_raw = age_after_missing
    
    age_capped = max(age_raw, age_params['MIN']) if not pd.isna(age_params['MIN']) else age_raw
    age_capped = min(age_capped, age_params['MAX']) if not pd.isna(age_params['MAX']) else age_capped
    print(f"  After capping (MIN={age_params['MIN']}, MAX={age_params['MAX']}): {age_capped}")
    
    age_std_manual = (age_capped - age_params['MEAN']) / age_params['ST.DEV']
    print(f"  Standardized (Z-score): ({age_capped} - {age_params['MEAN']}) / {age_params['ST.DEV']} = {age_std_manual:.6f}")
    print(f"  Computed standardized value: {worst_contract['AGE_std']:.6f}")
    print(f"  Match: {abs(age_std_manual - worst_contract['AGE_std']) < 1e-10}")
    
    print("\nAll Standardized Values:")
    print(f"  AGE_std: {worst_contract['AGE_std']:.6f}")
    print(f"  DEBT_RATIO_std: {worst_contract['DEBT_RATIO_std']:.6f}")
    print(f"  MAX_DPD_std: {worst_contract['MAX_DPD_std']:.6f}")
    print(f"  MIN_M_LAST_DPD_std: {worst_contract['MIN_M_LAST_DPD_std']:.6f}")
    print(f"  EDUCATION_1: {worst_contract['EDUCATION_1']}")
    print(f"  EDUCATION_2: {worst_contract['EDUCATION_2']}")
    print(f"  EDUCATION_3: {worst_contract['EDUCATION_3']}")


def verify_logit_calculation(worst_contract, model_params, intercept):
    print("\n" + "=" * 80)
    print("STEP 4: LOG-ODDS (SCORE) CALCULATION VERIFICATION")
    print("=" * 80)
    
    logit_components = {
        'INTERCEPT': intercept,
        'AGE': model_params['AGE']['ESTIMATE'] * worst_contract['AGE_std'],
        'EDUCATION_1': model_params['EDUCATION_1']['ESTIMATE'] * worst_contract['EDUCATION_1'],
        'EDUCATION_2': model_params['EDUCATION_2']['ESTIMATE'] * worst_contract['EDUCATION_2'],
        'EDUCATION_3': model_params['EDUCATION_3']['ESTIMATE'] * worst_contract['EDUCATION_3'],
        'DEBT_RATIO': model_params['DEBT_RATIO']['ESTIMATE'] * worst_contract['DEBT_RATIO_std'],
        'MAX_DPD': model_params['MAX_DPD']['ESTIMATE'] * worst_contract['MAX_DPD_std'],
        'MIN_M_LAST_DPD': model_params['MIN_M_LAST_DPD']['ESTIMATE'] * worst_contract['MIN_M_LAST_DPD_std']
    }
    
    print("\nLog-Odds Components:")
    for component, value in logit_components.items():
        print(f"  {component}: {value:.6f}")
    
    logit_manual = sum(logit_components.values())
    print(f"\nManual Log-Odds Sum: {logit_manual:.6f}")
    print(f"Computed LOGIT_PD: {worst_contract['LOGIT_PD']:.6f}")
    print(f"Match: {abs(logit_manual - worst_contract['LOGIT_PD']) < 1e-10}")


def verify_pd_transformation(worst_contract):
    print("\n" + "=" * 80)
    print("STEP 5: PD TRANSFORMATION VERIFICATION")
    print("=" * 80)
    
    pd_manual_correct = 1 / (1 + np.exp(-worst_contract['LOGIT_PD']))
    pd_manual_wrong = 1 / (1 + np.exp(worst_contract['LOGIT_PD']))
    
    print(f"\nLog-Odds (Score): {worst_contract['LOGIT_PD']:.6f}")
    print(f"\nCorrect Formula: PD = 1 / (1 + e^(-Score))")
    print(f"  Manual PD (correct): {pd_manual_correct:.6e}")
    print(f"  Computed PD_REPLICATED: {worst_contract['PD_REPLICATED']:.6e}")
    print(f"  Match: {abs(pd_manual_correct - worst_contract['PD_REPLICATED']) < 1e-10}")
    
    print(f"\nWrong Formula Check: PD = 1 / (1 + e^(+Score))")
    print(f"  Manual PD (wrong sign): {pd_manual_wrong:.6e}")
    print(f"  Original PD: {worst_contract['PD']}")
    
    print(f"\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Original PD: {worst_contract['PD']}")
    print(f"Replicated PD: {worst_contract['PD_REPLICATED']:.6e}")
    print(f"Difference: {worst_contract['PD_DIFF']:.6e}")
    print(f"Percentage Error: {(worst_contract['PD_DIFF'] / pd.to_numeric(worst_contract['PD'], errors='coerce')) * 100:.2f}%")


def replicate_pd_estimate_cleaned(df_master, par_model):
    model_params = {}
    for _, row in par_model.iterrows():
        var_name = row['VARIABLE']
        model_params[var_name] = {
            'MEAN': row['MEAN'],
            'ST.DEV': row['ST.DEV'],
            'MIN': row['MIN'],
            'MAX': row['MAX'],
            'MISSING_VALUE': row['MISSING_VALUE'],
            'ESTIMATE': row['ESTIMATE']
        }
    
    # Fix coefficient signs: make negative
    intercept = -model_params['INTERCEPT']['ESTIMATE']
    print(f"Intercept (negated): {intercept}")
    
    def standardize_variable(value, var_name):
        params = model_params[var_name]
        if pd.isna(value):
            value = params['MISSING_VALUE']
        if not pd.isna(params['MIN']):
            value = max(value, params['MIN'])
        if not pd.isna(params['MAX']):
            value = min(value, params['MAX'])
        if not pd.isna(params['MEAN']) and not pd.isna(params['ST.DEV']):
            standardized = (value - params['MEAN']) / params['ST.DEV']
        else:
            standardized = value
        return standardized
    
    df_master['AGE_std'] = df_master['AGE'].apply(lambda x: standardize_variable(x, 'AGE'))
    df_master['DEBT_RATIO_std'] = df_master['DEBT_RATIO'].apply(lambda x: standardize_variable(x, 'DEBT_RATIO'))
    df_master['MAX_DPD_std'] = df_master['DPD'].apply(lambda x: standardize_variable(x, 'MAX_DPD'))
    df_master['MIN_M_LAST_DPD_std'] = df_master['M_LAST_DPD'].apply(lambda x: standardize_variable(x, 'MIN_M_LAST_DPD'))
    
    df_master['EDUCATION_1'] = (df_master['EDUCATION'] == 1).astype(int)
    df_master['EDUCATION_2'] = (df_master['EDUCATION'] == 2).astype(int)
    df_master['EDUCATION_3'] = (df_master['EDUCATION'] == 3).astype(int)
    
    df_master.loc[df_master['EDUCATION'].isna(), 'EDUCATION_1'] = 1
    df_master.loc[df_master['EDUCATION'].isna(), 'EDUCATION_2'] = 0
    df_master.loc[df_master['EDUCATION'].isna(), 'EDUCATION_3'] = 0
    
    df_master['LOGIT_PD'] = (
        intercept +
        -model_params['AGE']['ESTIMATE'] * df_master['AGE_std'] +
        -model_params['EDUCATION_1']['ESTIMATE'] * df_master['EDUCATION_1'] +
        -model_params['EDUCATION_2']['ESTIMATE'] * df_master['EDUCATION_2'] +
        -model_params['EDUCATION_3']['ESTIMATE'] * df_master['EDUCATION_3'] +
        -model_params['DEBT_RATIO']['ESTIMATE'] * df_master['DEBT_RATIO_std'] +
        -model_params['MAX_DPD']['ESTIMATE'] * df_master['MAX_DPD_std'] +
        -model_params['MIN_M_LAST_DPD']['ESTIMATE'] * df_master['MIN_M_LAST_DPD_std']
    )
    
    df_master['PD_REPLICATED'] = 1 / (1 + np.exp(-df_master['LOGIT_PD']))
    
    pd_numeric = pd.to_numeric(df_master['PD'], errors='coerce')
    df_master['PD_DIFF'] = abs(pd_numeric - df_master['PD_REPLICATED'])
    mae = df_master['PD_DIFF'].mean()
    max_diff = df_master['PD_DIFF'].max()
    
    print(f"\nScore (LOGIT_PD) statistics:")
    print(f"  Mean: {df_master['LOGIT_PD'].mean():.2f}")
    print(f"  Min: {df_master['LOGIT_PD'].min():.2f}")
    print(f"  Max: {df_master['LOGIT_PD'].max():.2f}")
    print(f"  (Expected: negative values for low-risk contracts, e.g., around -16)")
    
    print(f"\nPD Replication Results:")
    print(f"  MAE: {mae:.2e}")
    print(f"  Max diff: {max_diff:.2e}")
    print(f"  Mean PD original: {pd_numeric.mean():.2e}")
    print(f"  Mean PD replicated: {df_master['PD_REPLICATED'].mean():.2e}")
    print(f"  PD replication {'successful' if mae < 1e-4 else f'MAE: {mae:.2e}'}")
    
    return df_master


def plot_calibration_and_roc(df_master, n_bins=50):
    pd_numeric = pd.to_numeric(df_master['PD'], errors='coerce')
    df_master['PD_BIN'] = pd.qcut(pd_numeric, q=n_bins, duplicates='drop', labels=False)
    
    calibration_data = []
    for bin_num in sorted(df_master['PD_BIN'].dropna().unique()):
        bin_data = df_master[df_master['PD_BIN'] == bin_num]
        if len(bin_data) > 0:
            bin_pd_numeric = pd.to_numeric(bin_data['PD'], errors='coerce')
            calibration_data.append({
                'Mean_PD': bin_pd_numeric.mean(),
                'Observed_Default_Rate': bin_data['DFLT_FLAG'].mean()
            })
    
    df_calibration = pd.DataFrame(calibration_data)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].scatter(df_calibration['Mean_PD'], df_calibration['Observed_Default_Rate'])
    axes[0].plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
    axes[0].set_xlabel('Predicted PD')
    axes[0].set_ylabel('Observed Default Rate')
    axes[0].set_title('Calibration Plot')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_xlim([-0.05, 1.05])
    axes[0].set_ylim([-0.05, 1.05])
    
    fpr, tpr, _ = roc_curve(df_master['DFLT_FLAG'], pd_numeric)
    roc_auc = auc(fpr, tpr)
    
    axes[1].plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.4f})')
    axes[1].plot([0, 1], [0, 1], '--', label='Random Classifier')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    print(f"AUC: {roc_auc:.4f}")
    if roc_auc >= 0.9:
        print("Excellent discrimination")
    elif roc_auc >= 0.8:
        print("Good discrimination")
    elif roc_auc >= 0.7:
        print("Fair discrimination")
    else:
        print("Poor discrimination")
    
    return fig, axes, roc_auc


def plot_violin_by_year(df_master, numeric_features=None, year_col='YEAR', figsize=(15, 10)):
    if numeric_features is None:
        if 'PD_numeric' not in df_master.columns:
            df_master['PD_numeric'] = pd.to_numeric(df_master['PD'], errors='coerce')
        numeric_features = ['AGE', 'DEBT_RATIO', 'DPD', 'M_LAST_DPD', 'PD_numeric']
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    years = sorted(df_master[year_col].unique())
    
    for i, f in enumerate(numeric_features):
        if f in df_master.columns:
            ax = axes.flatten()[i]
            data_by_year = [df_master[df_master[year_col] == y][f].dropna() for y in years]
            ax.violinplot(data_by_year, positions=range(len(years)), vert=False)
            
            for j, data in enumerate(data_by_year):
                if len(data) > 0:
                    mean_val = data.mean()
                    median_val = data.median()
                    q1 = data.quantile(0.25)
                    q3 = data.quantile(0.75)
                    
                    ax.scatter([mean_val], [j], marker='x', color='red', s=50, zorder=3, label='Mean' if j == 0 else '')
                    ax.scatter([median_val], [j], marker='o', color='blue', s=30, zorder=3, label='Median' if j == 0 else '')
                    ax.plot([q1, q3], [j, j], color='green', linewidth=2, zorder=2, label='IQR' if j == 0 else '')
            
            ax.set_yticks(range(len(years)))
            ax.set_yticklabels(years)
            ax.set_title(f)
            ax.set_ylabel('Year')
            ax.set_xlabel('Value')
            ax.grid(True)
            if i == 0:
                ax.legend(loc='upper right', fontsize=8)
    
    axes.flatten()[5].axis('off')
    plt.tight_layout()
    return fig, axes


def plot_risk_differentiation(df_master, figsize=(15, 5), print_summary=True):
    df_master['PD_numeric'] = pd.to_numeric(df_master['PD'], errors='coerce')
    df_master['AGE_BUCKET'] = pd.cut(df_master['AGE'], bins=[0, 30, 40, 50, 60, 100], labels=['<30', '30-40', '40-50', '50-60', '60+'])
    df_master['DPD_BUCKET'] = pd.cut(df_master['DPD'].fillna(0), bins=[-1, 0, 30, 60, 90, 120, 400], labels=['0', '1-30', '31-60', '61-90', '91-120', '120+'])
    
    age_risk = df_master[df_master['AGE_BUCKET'].notna()].groupby('AGE_BUCKET').agg({'PD_numeric': 'mean', 'DFLT_FLAG': 'mean'}).reset_index()
    age_risk.columns = ['Bucket', 'Mean_PD', 'Default_Rate']
    age_risk = age_risk[age_risk['Mean_PD'].notna() & age_risk['Default_Rate'].notna()]
    
    edu_risk = df_master[df_master['EDUCATION'].notna()].groupby('EDUCATION').agg({'PD_numeric': 'mean', 'DFLT_FLAG': 'mean'}).reset_index()
    edu_risk.columns = ['EDUCATION', 'Mean_PD', 'Default_Rate']
    edu_risk['Education_Label'] = edu_risk['EDUCATION'].map({1: 'Basic/Student', 2: 'Secondary', 3: 'Tertiary'})
    edu_risk = edu_risk[edu_risk['Mean_PD'].notna() & edu_risk['Default_Rate'].notna()]
    
    dpd_risk = df_master[df_master['DPD_BUCKET'].notna()].groupby('DPD_BUCKET').agg({'PD_numeric': 'mean', 'DFLT_FLAG': 'mean'}).reset_index()
    dpd_risk.columns = ['Bucket', 'Mean_PD', 'Default_Rate']
    dpd_risk = dpd_risk[dpd_risk['Mean_PD'].notna() & dpd_risk['Default_Rate'].notna()]
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    x_age = range(len(age_risk))
    axes[0].bar([x - 0.2 for x in x_age], age_risk['Mean_PD'], width=0.4, label='Mean PD')
    axes[0].bar([x + 0.2 for x in x_age], age_risk['Default_Rate'], width=0.4, label='Default Rate')
    axes[0].set_xticks(x_age)
    axes[0].set_xticklabels(age_risk['Bucket'])
    axes[0].set_xlabel('Age Bucket')
    axes[0].set_ylabel('Rate')
    axes[0].set_title('Age')
    axes[0].legend()
    axes[0].grid(True)
    
    x_edu = range(len(edu_risk))
    axes[1].bar([x - 0.2 for x in x_edu], edu_risk['Mean_PD'], width=0.4, label='Mean PD')
    axes[1].bar([x + 0.2 for x in x_edu], edu_risk['Default_Rate'], width=0.4, label='Default Rate')
    axes[1].set_xticks(x_edu)
    axes[1].set_xticklabels(edu_risk['Education_Label'], rotation=45, ha='right')
    axes[1].set_xlabel('Education Level')
    axes[1].set_ylabel('Rate')
    axes[1].set_title('Education')
    axes[1].legend()
    axes[1].grid(True)
    
    x_dpd = range(len(dpd_risk))
    axes[2].bar([x - 0.2 for x in x_dpd], dpd_risk['Mean_PD'], width=0.4, label='Mean PD')
    axes[2].bar([x + 0.2 for x in x_dpd], dpd_risk['Default_Rate'], width=0.4, label='Default Rate')
    axes[2].set_xticks(x_dpd)
    axes[2].set_xticklabels(dpd_risk['Bucket'])
    axes[2].set_xlabel('DPD Bucket')
    axes[2].set_ylabel('Rate')
    axes[2].set_title('DPD')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    
    if print_summary:
        print("Risk Differentiation Summary:")
        print("\nAge Buckets:")
        age_risk['Difference'] = age_risk['Default_Rate'] - age_risk['Mean_PD']
        print(age_risk.round(2).to_string(index=False))
        print("\nEducation Levels:")
        edu_risk['Difference'] = edu_risk['Default_Rate'] - edu_risk['Mean_PD']
        print(edu_risk[['Education_Label', 'Mean_PD', 'Default_Rate', 'Difference']].round(2).to_string(index=False))
        print("\nDPD Buckets:")
        dpd_risk['Difference'] = dpd_risk['Default_Rate'] - dpd_risk['Mean_PD']
        print(dpd_risk.round(2).to_string(index=False))
    
    return fig, axes, age_risk, edu_risk, dpd_risk


def plot_auc_time_series(df_master, year_col='YEAR', pd_col='PD', dflt_flag_col='DFLT_FLAG', figsize=(6, 4), print_summary=True):
    from sklearn.metrics import roc_auc_score
    
    years = sorted(df_master[year_col].unique())
    auc_by_year = [{'YEAR': y, 'AUC': roc_auc_score(df_master[df_master[year_col] == y][dflt_flag_col], 
                                                     pd.to_numeric(df_master[df_master[year_col] == y][pd_col], errors='coerce')),
                    'N': len(df_master[df_master[year_col] == y])} 
                   for y in years if df_master[df_master[year_col] == y][dflt_flag_col].nunique() > 1]
    df_auc_time = pd.DataFrame(auc_by_year)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(df_auc_time['YEAR'], df_auc_time['AUC'], marker='o', linewidth=2, markersize=10, color='purple')
    ax.axhline(y=0.5, color='r', linestyle='--', label='Random Classifier (AUC=0.5)')
    ax.set_xlabel('Year')
    ax.set_ylabel('AUC')
    ax.set_title('Model Discrimination Stability Over Time')
    ax.set_xticks(df_auc_time['YEAR'])
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim([0.4, 1.0])
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    
    if print_summary:
        print("AUC by Year:")
        print(df_auc_time.to_string(index=False))
        if len(df_auc_time) > 1:
            auc_std = df_auc_time['AUC'].std()
            auc_range = df_auc_time['AUC'].max() - df_auc_time['AUC'].min()
            print(f"\nAUC Stability Metrics:")
            print(f"  Standard Deviation: {auc_std:.4f}")
            print(f"  Range: {auc_range:.4f}")
            print(f"  Mean AUC: {df_auc_time['AUC'].mean():.4f}")
            if auc_std < 0.05:
                print("  Model shows good stability over time")
            elif auc_std < 0.1:
                print("  Model shows moderate stability over time")
            else:
                print("  Model shows high variability over time")
    
    return fig, ax, df_auc_time

