import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def setup_style():
    # Set a professional scientific style
    sns.set_theme(context='talk', style='whitegrid', font='sans-serif', font_scale=0.9)
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10

def plot_attribution_comparison(results_dict, top_n=12):
    """
    Comparison bar chart with professional formatting.
    """
    setup_style()
    df = pd.DataFrame(results_dict)
    
    # Sort by the most "advanced" model (Markov) to highlight differences
    if 'Markov' in df.columns:
        sorter = 'Markov'
    else:
        sorter = df.columns[0]
        
    df['total'] = df.sum(axis=1) # temp for sorting if needed
    df = df.sort_values(sorter, ascending=False).head(top_n).drop('total', axis=1, errors='ignore')
    
    # Melt for seaborn
    df_melt = df.reset_index().melt(id_vars='index', var_name='Model', value_name='Conversions')
    
    plt.figure(figsize=(14, 8))
    
    # Professional Palette
    palette = sns.color_palette("mako", n_colors=len(results_dict))
    
    ax = sns.barplot(
        data=df_melt, 
        x='index', 
        y='Conversions', 
        hue='Model', 
        palette=palette,
        edgecolor='black',
        linewidth=0.5
    )
    
    plt.title('Attribution Model Comparison: Identifying Hidden Value')
    plt.xlabel('Marketing Channel / Campaign', labelpad=10)
    plt.ylabel('Attributed Conversions', labelpad=10)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Attribution Model', bbox_to_anchor=(1.01, 1), loc='upper left')
    
    # Add value annotations for the primary model
    # for container in ax.containers:
    #     ax.bar_label(container, fmt='%.0f', padding=3, fontsize=8)
        
    plt.tight_layout()
    # plt.show() # intended for saving
    return plt

def plot_roas_comparison(attribution_series, cost_series, top_n=15):
    """
    Dual-axis chart: Conversions (Bar) and ROAS (Line/Dot).
    """
    setup_style()
    
    # Data Prep
    df = pd.DataFrame({
        'Attributed Conversions': attribution_series,
        'Spend': cost_series
    })
    
    # Calculate ROAS (assuming Revenue ~ Conversions * AvgOrderValue, here just Conversions/Spend proxy)
    # Let's call it Efficiency => Conversions per $1k Spend
    df['Efficiency'] = (df['Attributed Conversions'] / df['Spend']) * 1000 
    
    # Sort by Spend to see where the money goes
    df = df.sort_values('Spend', ascending=False).head(top_n)
    
    fig, ax1 = plt.subplots(figsize=(16, 8))
    
    # Bar Chart: Spend
    color_spend = 'lightgray'
    ax1.set_xlabel('Campaign', labelpad=10)
    ax1.set_ylabel('Total Spend ($)', color='gray')
    bars = ax1.bar(df.index, df['Spend'], color=color_spend, label='Spend', alpha=0.6, width=0.6)
    ax1.tick_params(axis='y', labelcolor='gray')
    ax1.set_xticklabels(df.index, rotation=45, ha='right')
    
    # Axis 2: Efficiency (ROAS)
    ax2 = ax1.twinx()
    color_roas = '#2ecc71' # Emerald Green
    ax2.set_ylabel('Efficiency (Conversions per $1k)', color=color_roas, fontweight='bold')
    
    # Line plot with markers
    line = ax2.plot(
        df.index, 
        df['Efficiency'], 
        color=color_roas, 
        marker='o', 
        markersize=8, 
        linewidth=2.5, 
        label='Efficiency (ROAS)'
    )
    
    # Add labels to points
    for i, txt in enumerate(df['Efficiency']):
        ax2.annotate(f"{txt:.1f}", (i, df['Efficiency'].iloc[i]), 
                     xytext=(0, 8), textcoords='offset points', 
                     ha='center', fontsize=9, color=color_roas, fontweight='bold')
    
    ax2.tick_params(axis='y', labelcolor=color_roas)
    ax2.grid(False) # Turn off grid for secondary axis to avoid clutter
    
    plt.title('Allocating Budget: Spend vs Efficiency', pad=20)
    
    # Custom Legend
    # lines_1, labels_1 = ax1.get_legend_handles_labels()
    # lines_2, labels_2 = ax2.get_legend_handles_labels()
    # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
    
    plt.tight_layout()
    return plt

def plot_removal_effects(removal_effects, top_n=20):
    """
    Horizontal bar chart showing the 'Removal Effect' (Importance) of each channel.
    """
    setup_style()
    
    s = pd.Series(removal_effects).sort_values(ascending=False).head(top_n)
    
    plt.figure(figsize=(12, 10))
    
    # Gradient palette based on value
    norm = plt.Normalize(s.min(), s.max())
    colors = plt.cm.viridis(norm(s.values))
    
    sns.barplot(x=s.values, y=s.index, palette='viridis')
    
    plt.title('Markov Model: Channel Importance (Removal Effect)')
    plt.xlabel('Removal Effect (Probability Drop)')
    plt.ylabel('Campaign')
    
    plt.tight_layout()
    return plt
