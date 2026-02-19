import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

# Load datasets
campaigns = pd.read_csv('resources_2/datasets/dim_campaigns.csv')
products = pd.read_csv('resources_2/datasets/dim_products.csv')
stores = pd.read_csv('resources_2/datasets/dim_stores.csv')
events = pd.read_csv('resources_2/datasets/fact_events.csv')

# Merge data
events = events.merge(products, on='product_code', how='left')
events = events.merge(stores, on='store_id', how='left')
events = events.merge(campaigns, on='campaign_id', how='left')

print("Data loaded successfully!")
print(f"Events shape: {events.shape}")

# ============================================================================
# VISUALIZATION 1: Number of Stores in Each City
# ============================================================================
print("\n=== VISUALIZATION 1: Stores by City ===")
stores_by_city = stores['city'].value_counts().sort_values(ascending=False)
print(stores_by_city)

fig, ax = plt.subplots(figsize=(14, 7))
colors = plt.cm.viridis(np.linspace(0, 1, len(stores_by_city)))
bars = ax.bar(stores_by_city.index, stores_by_city.values, color=colors, edgecolor='black', linewidth=1.2)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontweight='bold', fontsize=10)

ax.set_xlabel('City', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Stores', fontsize=12, fontweight='bold')
ax.set_title('Store Distribution Across Cities', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('resources_2/visualizations/01_stores_by_city.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 01_stores_by_city.svg")

# Insights
top_city = stores_by_city.index[0]
bengaluru_stores = stores_by_city.get('Bengaluru', 0)
hyderabad_stores = stores_by_city.get('Hyderabad', 0)
chennai_stores = stores_by_city.get('Chennai', 0)
print(f"\nKey Insights:")
print(f"- {top_city} has the most stores with {stores_by_city[top_city]} locations")
print(f"- Bengaluru: {bengaluru_stores} stores")
print(f"- Hyderabad: {hyderabad_stores} stores")
print(f"- Chennai: {chennai_stores} stores")
print(f"- Bengaluru has {bengaluru_stores - hyderabad_stores} more stores than Hyderabad")
print(f"- Bengaluru has {bengaluru_stores - chennai_stores} more stores than Chennai")

# ============================================================================
# VISUALIZATION 2: Sankranti Campaign Sales by Category (Pie Chart)
# ============================================================================
print("\n=== VISUALIZATION 2: Sankranti Campaign by Category ===")
sankranti_data = events[events['campaign_name'] == 'Sankranti'].copy()
sankranti_data['quantity_sold(after_promo)'] = pd.to_numeric(sankranti_data['quantity_sold(after_promo)'], errors='coerce')
category_sales = sankranti_data.groupby('category')['quantity_sold(after_promo)'].sum().sort_values(ascending=False)
print(category_sales)

fig, ax = plt.subplots(figsize=(12, 8))
colors_pie = plt.cm.Set3(np.linspace(0, 1, len(category_sales)))
wedges, texts, autotexts = ax.pie(category_sales.values, labels=category_sales.index, autopct='%1.1f%%',
                                    colors=colors_pie, startangle=90, textprops={'fontsize': 10})
for autotext in autotexts:
    autotext.set_color('black')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)
ax.set_title('Sankranti Campaign: Quantity Sold by Product Category', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('resources_2/visualizations/02_sankranti_category_pie.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 02_sankranti_category_pie.svg")

print(f"\nKey Insights:")
for cat, val in category_sales.items():
    pct = (val / category_sales.sum()) * 100
    print(f"- {cat}: {val:,.0f} units ({pct:.1f}%)")

# ============================================================================
# VISUALIZATION 3: Correlation Heatmap
# ============================================================================
print("\n=== VISUALIZATION 3: Correlation Heatmap ===")
events_numeric = events.copy()
events_numeric['base_price(after_promo)'] = pd.to_numeric(events_numeric['base_price(after_promo)'], errors='coerce')
events_numeric['quantity_sold(after_promo)'] = pd.to_numeric(events_numeric['quantity_sold(after_promo)'], errors='coerce')

# Create correlation matrix
corr_data = events_numeric[['base_price(after_promo)', 'quantity_sold(after_promo)']].corr()
print(corr_data)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr_data, annot=True, fmt='.3f', cmap='coolwarm', center=0, 
            square=True, linewidths=2, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1)
ax.set_title('Correlation: Base Price (After Promo) vs Quantity Sold (After Promo)', 
             fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('resources_2/visualizations/03_correlation_heatmap.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 03_correlation_heatmap.svg")

correlation_value = corr_data.iloc[0, 1]
print(f"\nKey Insights:")
print(f"- Correlation coefficient: {correlation_value:.3f}")
if abs(correlation_value) < 0.3:
    print(f"- Weak relationship between price and quantity sold")
    print(f"- Price changes have minimal impact on sales volume")
elif correlation_value < 0:
    print(f"- Negative correlation: Higher prices lead to lower sales")
else:
    print(f"- Positive correlation: Higher prices associated with higher sales")

# ============================================================================
# VISUALIZATION 4: Distribution Histograms by Category
# ============================================================================
print("\n=== VISUALIZATION 4: Distribution by Category ===")
events['quantity_sold(before_promo)'] = pd.to_numeric(events['quantity_sold(before_promo)'], errors='coerce')
categories = events['category'].unique()
categories = [c for c in categories if pd.notna(c)]

fig, axes = plt.subplots(len(categories), 1, figsize=(12, 4*len(categories)))
if len(categories) == 1:
    axes = [axes]

for idx, cat in enumerate(sorted(categories)):
    cat_data = events[events['category'] == cat]['quantity_sold(before_promo)'].dropna()
    axes[idx].hist(cat_data, bins=30, color=plt.cm.tab10(idx), edgecolor='black', alpha=0.7)
    axes[idx].set_xlabel('Quantity Sold (Before Promo)', fontsize=10, fontweight='bold')
    axes[idx].set_ylabel('Frequency', fontsize=10, fontweight='bold')
    axes[idx].set_title(f'{cat}: Distribution of Quantity Sold Before Promotion', fontsize=11, fontweight='bold')
    axes[idx].grid(axis='y', alpha=0.3)
    
    # Add statistics
    mean_val = cat_data.mean()
    median_val = cat_data.median()
    axes[idx].axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.1f}')
    axes[idx].axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.1f}')
    axes[idx].legend()

plt.tight_layout()
plt.savefig('resources_2/visualizations/04_distribution_histograms.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 04_distribution_histograms.svg")

print(f"\nKey Insights:")
for cat in sorted(categories):
    cat_data = events[events['category'] == cat]['quantity_sold(before_promo)'].dropna()
    print(f"- {cat}:")
    print(f"  Mean: {cat_data.mean():.1f}, Median: {cat_data.median():.1f}, StdDev: {cat_data.std():.1f}")

# ============================================================================
# VISUALIZATION 5: ISU% Across Cities (Line Chart)
# ============================================================================
print("\n=== VISUALIZATION 5: ISU% Across Cities ===")
events['base_price(before_promo)'] = pd.to_numeric(events['base_price(before_promo)'], errors='coerce')

# Calculate ISU% by city
city_isu = {}
for city in events['city'].dropna().unique():
    city_data = events[events['city'] == city]
    qty_before = city_data['quantity_sold(before_promo)'].sum()
    qty_after = city_data['quantity_sold(after_promo)'].sum()
    if qty_before > 0:
        isu = ((qty_after - qty_before) / qty_before) * 100
        city_isu[city] = isu

city_isu_df = pd.DataFrame(list(city_isu.items()), columns=['City', 'ISU%']).sort_values('ISU%', ascending=False)
print(city_isu_df)

fig, ax = plt.subplots(figsize=(14, 7))
sorted_df = city_isu_df.sort_values('ISU%')
colors_line = ['green' if x > 0 else 'red' for x in sorted_df['ISU%']]
ax.barh(sorted_df['City'], sorted_df['ISU%'], color=colors_line, edgecolor='black', linewidth=1.2)

for i, (city, isu) in enumerate(zip(sorted_df['City'], sorted_df['ISU%'])):
    ax.text(isu, i, f'{isu:.2f}%', va='center', ha='left' if isu > 0 else 'right', fontweight='bold', fontsize=9)

ax.axvline(0, color='black', linewidth=1)
ax.set_xlabel('ISU% (Incremental Sold Units %)', fontsize=12, fontweight='bold')
ax.set_title('ISU% Effectiveness Across Cities', fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('resources_2/visualizations/05_isu_by_city.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 05_isu_by_city.svg")

print(f"\nKey Insights:")
highest_isu_city = city_isu_df.iloc[0]
lowest_isu_city = city_isu_df.iloc[-1]
print(f"- Highest ISU%: {highest_isu_city['City']} with {highest_isu_city['ISU%']:.2f}%")
print(f"- Lowest ISU%: {lowest_isu_city['City']} with {lowest_isu_city['ISU%']:.2f}%")
print(f"- Average ISU% across all cities: {city_isu_df['ISU%'].mean():.2f}%")

# ============================================================================
# VISUALIZATION 6: Promotion Types in Hyderabad (Scatter Plot)
# ============================================================================
print("\n=== VISUALIZATION 6: Hyderabad Promotion Analysis ===")
hyderabad_data = events[events['city'] == 'Hyderabad'].copy()

promo_analysis = []
for promo in hyderabad_data['promo_type'].dropna().unique():
    promo_data = hyderabad_data[hyderabad_data['promo_type'] == promo]
    
    rev_before = (promo_data['base_price(before_promo)'].astype(float) * 
                  promo_data['quantity_sold(before_promo)'].astype(float)).sum()
    rev_after = (promo_data['base_price(after_promo)'].astype(float) * 
                 promo_data['quantity_sold(after_promo)'].astype(float)).sum()
    
    qty_before = promo_data['quantity_sold(before_promo)'].astype(float).sum()
    qty_after = promo_data['quantity_sold(after_promo)'].astype(float).sum()
    
    ir = ((rev_after - rev_before) / rev_before * 100) if rev_before > 0 else 0
    isu = ((qty_after - qty_before) / qty_before * 100) if qty_before > 0 else 0
    
    promo_analysis.append({
        'Promo Type': promo,
        'ISU': isu,
        'IR': ir,
        'Count': len(promo_data)
    })

promo_df = pd.DataFrame(promo_analysis)
print(promo_df)

fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(promo_df['ISU'], promo_df['IR'], s=promo_df['Count']*5, 
                     alpha=0.6, c=range(len(promo_df)), cmap='viridis', edgecolor='black', linewidth=2)

for idx, row in promo_df.iterrows():
    ax.annotate(row['Promo Type'], (row['ISU'], row['IR']), 
                xytext=(5, 5), textcoords='offset points', fontweight='bold', fontsize=9)

ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('ISU% (Incremental Sold Units)', fontsize=12, fontweight='bold')
ax.set_ylabel('IR% (Incremental Revenue)', fontsize=12, fontweight='bold')
ax.set_title('Hyderabad: Promotion Type Effectiveness\n(Bubble size = frequency of promotion)', 
             fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('resources_2/visualizations/06_hyderabad_promo_scatter.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 06_hyderabad_promo_scatter.svg")

print(f"\nKey Insights:")
best_isu = promo_df.loc[promo_df['ISU'].idxmax()]
best_ir = promo_df.loc[promo_df['IR'].idxmax()]
print(f"- Highest ISU%: {best_isu['Promo Type']} with {best_isu['ISU']:.2f}%")
print(f"- Highest IR%: {best_ir['Promo Type']} with {best_ir['IR']:.2f}%")
for _, row in promo_df.iterrows():
    print(f"- {row['Promo Type']}: ISU%={row['ISU']:.2f}%, IR%={row['IR']:.2f}%")

# ============================================================================
# VISUALIZATION 7: Bengaluru Revenue Before/After by Category
# ============================================================================
print("\n=== VISUALIZATION 7: Bengaluru Revenue Analysis ===")
bengaluru_data = events[events['city'] == 'Bengaluru'].copy()

revenue_analysis = []
for cat in bengaluru_data['category'].dropna().unique():
    cat_data = bengaluru_data[bengaluru_data['category'] == cat]
    
    rev_before = (cat_data['base_price(before_promo)'].astype(float) * 
                  cat_data['quantity_sold(before_promo)'].astype(float)).sum()
    rev_after = (cat_data['base_price(after_promo)'].astype(float) * 
                 cat_data['quantity_sold(after_promo)'].astype(float)).sum()
    
    revenue_analysis.append({
        'Category': cat,
        'Before': rev_before,
        'After': rev_after
    })

revenue_df = pd.DataFrame(revenue_analysis).sort_values('Before', ascending=False)
print(revenue_df)

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(revenue_df))
width = 0.35

bars1 = ax.bar(x - width/2, revenue_df['Before'], width, label='Before Promotion', 
               color='lightcoral', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, revenue_df['After'], width, label='After Promotion', 
               color='lightgreen', edgecolor='black', linewidth=1.2)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'₹{height/1000:.0f}K',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xlabel('Product Category', fontsize=12, fontweight='bold')
ax.set_ylabel('Revenue (₹)', fontsize=12, fontweight='bold')
ax.set_title('Bengaluru: Revenue Before and After Promotions by Category', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(revenue_df['Category'], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('resources_2/visualizations/07_bengaluru_revenue.svg', dpi=600, bbox_inches='tight')
print(f"Visualization saved: 07_bengaluru_revenue.svg")

print(f"\nKey Insights:")
total_before = revenue_df['Before'].sum()
total_after = revenue_df['After'].sum()
total_increase = total_after - total_before
total_ir = (total_increase / total_before) * 100

print(f"- Total revenue before: ₹{total_before:,.0f}")
print(f"- Total revenue after: ₹{total_after:,.0f}")
print(f"- Total increase: ₹{total_increase:,.0f} ({total_ir:.2f}%)")
print(f"\nBy Category:")
for _, row in revenue_df.iterrows():
    increase = row['After'] - row['Before']
    pct_change = (increase / row['Before'] * 100) if row['Before'] > 0 else 0
    print(f"- {row['Category']}: ₹{row['Before']:,.0f} → ₹{row['After']:,.0f} ({pct_change:+.2f}%)")

print("\n" + "="*80)
print("All visualizations generated successfully!")
print("="*80)
