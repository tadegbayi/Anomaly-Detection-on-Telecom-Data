# Visualization of Anomaly Clusters vs Normal Records
# Telecom Data 2025 with Predictions

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the data
print("Loading Telecom_Data_2025_with_predictions.csv...")
df = pd.read_csv('Telecom_Data_2025_with_predictions.csv')

print(f"Total records: {len(df):,}")
print(f"Anomalies: {df['Anomaly_Flag'].sum():,}")
print(f"Normal: {(df['Anomaly_Flag'] == 0).sum():,}")

# Select numerical features for visualization
features = ['duration', 'charge', 'hour', 'dayofweek', 'month', 'call_direction_enc']
X = df[features].values
y = df['Anomaly_Flag'].values

# Create figure with multiple subplots
fig = plt.figure(figsize=(20, 12))

# 1. Duration vs Charge scatter plot
ax1 = plt.subplot(2, 3, 1)
scatter1 = ax1.scatter(df[df['Anomaly_Flag']==0]['duration'], 
                       df[df['Anomaly_Flag']==0]['charge'],
                       c='green', alpha=0.5, s=10, label='Normal')
scatter2 = ax1.scatter(df[df['Anomaly_Flag']==1]['duration'], 
                       df[df['Anomaly_Flag']==1]['charge'],
                       c='red', alpha=0.7, s=50, marker='x', label='Anomaly')
ax1.set_xlabel('Duration (seconds)', fontsize=12)
ax1.set_ylabel('Charge (₦)', fontsize=12)
ax1.set_title('Anomalies vs Normal: Duration vs Charge', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. PCA 2D Projection
print("\nPerforming PCA dimensionality reduction...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

ax2 = plt.subplot(2, 3, 2)
ax2.scatter(X_pca[y==0, 0], X_pca[y==0, 1], 
           c='green', alpha=0.5, s=10, label='Normal')
ax2.scatter(X_pca[y==1, 0], X_pca[y==1, 1], 
           c='red', alpha=0.7, s=50, marker='x', label='Anomaly')
ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
ax2.set_title('PCA Projection: Anomaly Clusters', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Duration distribution
ax3 = plt.subplot(2, 3, 3)
ax3.hist(df[df['Anomaly_Flag']==0]['duration'], bins=50, alpha=0.6, 
         color='green', label='Normal', density=True)
ax3.hist(df[df['Anomaly_Flag']==1]['duration'], bins=50, alpha=0.6, 
         color='red', label='Anomaly', density=True)
ax3.set_xlabel('Duration (seconds)', fontsize=12)
ax3.set_ylabel('Density', fontsize=12)
ax3.set_title('Duration Distribution', fontsize=14, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Charge distribution (log scale)
ax4 = plt.subplot(2, 3, 4)
ax4.hist(np.log1p(df[df['Anomaly_Flag']==0]['charge']), bins=50, alpha=0.6, 
         color='green', label='Normal', density=True)
ax4.hist(np.log1p(df[df['Anomaly_Flag']==1]['charge']), bins=50, alpha=0.6, 
         color='red', label='Anomaly', density=True)
ax4.set_xlabel('Log(Charge + 1)', fontsize=12)
ax4.set_ylabel('Density', fontsize=12)
ax4.set_title('Charge Distribution (Log Scale)', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Hour of Day vs Duration
ax5 = plt.subplot(2, 3, 5)
ax5.scatter(df[df['Anomaly_Flag']==0]['hour'], 
           df[df['Anomaly_Flag']==0]['duration'],
           c='green', alpha=0.5, s=10, label='Normal')
ax5.scatter(df[df['Anomaly_Flag']==1]['hour'], 
           df[df['Anomaly_Flag']==1]['duration'],
           c='red', alpha=0.7, s=50, marker='x', label='Anomaly')
ax5.set_xlabel('Hour of Day', fontsize=12)
ax5.set_ylabel('Duration (seconds)', fontsize=12)
ax5.set_title('Temporal Pattern: Hour vs Duration', fontsize=14, fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3)

# 6. Boxplot comparison
ax6 = plt.subplot(2, 3, 6)
boxplot_data = [df[df['Anomaly_Flag']==0]['duration'], 
                df[df['Anomaly_Flag']==1]['duration']]
bp = ax6.boxplot(boxplot_data, labels=['Normal', 'Anomaly'], 
                 patch_artist=True, showfliers=False)
bp['boxes'][0].set_facecolor('green')
bp['boxes'][1].set_facecolor('red')
ax6.set_ylabel('Duration (seconds)', fontsize=12)
ax6.set_title('Duration Comparison (Boxplot)', fontsize=14, fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')

plt.suptitle('Anomaly Detection Analysis - Telecom Data 2025', 
             fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('anomaly_clusters_visualization.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as: anomaly_clusters_visualization.png")
plt.show()

# Additional: t-SNE visualization (for deeper insight)
print("\nCreating t-SNE visualization (this may take a moment)...")
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

# Sample data for faster t-SNE (if dataset is large)
if len(df) > 10000:
    sample_size = 10000
    sample_idx = np.random.choice(len(df), sample_size, replace=False)
    X_sample = X[sample_idx]
    y_sample = y[sample_idx]
    print(f"Using {sample_size:,} samples for t-SNE visualization...")
else:
    X_sample = X
    y_sample = y

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_sample)

# t-SNE plot
ax1.scatter(X_tsne[y_sample==0, 0], X_tsne[y_sample==0, 1], 
           c='green', alpha=0.5, s=15, label='Normal')
ax1.scatter(X_tsne[y_sample==1, 0], X_tsne[y_sample==1, 1], 
           c='red', alpha=0.7, s=80, marker='x', label='Anomaly', linewidths=2)
ax1.set_xlabel('t-SNE Component 1', fontsize=12)
ax1.set_ylabel('t-SNE Component 2', fontsize=12)
ax1.set_title('t-SNE Projection: Anomaly Clusters', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Density plot
from scipy.stats import gaussian_kde
normal_points = X_tsne[y_sample==0]
anomaly_points = X_tsne[y_sample==1]

# Plot normal density
if len(normal_points) > 100:
    xy = np.vstack([normal_points[:, 0], normal_points[:, 1]])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y_vals, z = normal_points[idx, 0], normal_points[idx, 1], z[idx]
    ax2.scatter(x, y_vals, c=z, s=15, alpha=0.5, cmap='Greens', label='Normal')

# Plot anomalies
ax2.scatter(anomaly_points[:, 0], anomaly_points[:, 1], 
           c='red', alpha=0.8, s=80, marker='x', label='Anomaly', linewidths=2)
ax2.set_xlabel('t-SNE Component 1', fontsize=12)
ax2.set_ylabel('t-SNE Component 2', fontsize=12)
ax2.set_title('t-SNE Projection with Density', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('anomaly_tsne_visualization.png', dpi=300, bbox_inches='tight')
print("t-SNE visualization saved as: anomaly_tsne_visualization.png")
plt.show()

# Summary statistics
print("\n" + "="*70)
print("ANOMALY CLUSTER ANALYSIS SUMMARY")
print("="*70)

print("\nNormal Records:")
print(f"  Count: {(df['Anomaly_Flag']==0).sum():,}")
print(f"  Avg Duration: {df[df['Anomaly_Flag']==0]['duration'].mean():.2f} seconds")
print(f"  Avg Charge: ₦{df[df['Anomaly_Flag']==0]['charge'].mean():.2f}")

print("\nAnomalous Records:")
print(f"  Count: {df['Anomaly_Flag'].sum():,}")
print(f"  Avg Duration: {df[df['Anomaly_Flag']==1]['duration'].mean():.2f} seconds")
print(f"  Avg Charge: ₦{df[df['Anomaly_Flag']==1]['charge'].mean():.2f}")

print("\nPCA Variance Explained:")
print(f"  PC1: {pca.explained_variance_ratio_[0]:.2%}")
print(f"  PC2: {pca.explained_variance_ratio_[1]:.2%}")
print(f"  Total: {sum(pca.explained_variance_ratio_):.2%}")

print("\n" + "="*70)
print("Visualizations complete!")
print("="*70)
