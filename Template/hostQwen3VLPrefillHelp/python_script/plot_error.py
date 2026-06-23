import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

def parse_log_file(log_path):
    """
    Parse the log file and extract error metrics for each layer and step.
    
    Returns:
        dict: Dictionary with feature types as keys, containing dict of {layer_num: metrics}
    """
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Dictionary to store data: {feature_type: {layer_num: metrics}}
    features_data = defaultdict(dict)
    
    # Split by "Processing vision layer" to get each layer's section
    layer_sections = re.split(r'Processing vision layer (\d+)', content)
    
    # Process each layer (skip first element which is before layer 0)
    for i in range(1, len(layer_sections), 2):
        layer_num = int(layer_sections[i])
        layer_content = layer_sections[i + 1]
        
        # Find all error blocks
        error_pattern = r'Error after (.+?) comparison.*?\[info\]\s+Relative L1:\s+([\d.e+-]+).*?\[info\]\s+Relative L2:\s+([\d.e+-]+).*?\[info\]\s+Cosine similarity:\s+([\d.e+-]+).*?\[info\]\s+RMSE:\s+([\d.e+-]+)\s+\|\s+Max error:\s+([\d.e+-]+)'
        
        matches = re.finditer(error_pattern, layer_content, re.DOTALL)
        
        for match in matches:
            step_name = match.group(1).strip()
            rel_l1 = float(match.group(2))
            rel_l2 = float(match.group(3))
            cosine_sim = float(match.group(4))
            rmse = float(match.group(5))
            max_error = float(match.group(6))
            
            # Extract feature type by removing the layer number at the end
            # Actual patterns from log:
            #   "norm1 layer 0" -> "norm1"
            #   "qkv mm layer 10" -> "qkv mm"
            #   "mlp fc1 layer no gelu 0" -> "mlp fc1 no gelu"
            #   "mlp fc1 gelu layer 0" -> "mlp fc1 gelu"
            
            # Strategy: Remove " \d+$" from the end (the layer number)
            # Then remove the word "layer" if it exists
            feature_type = re.sub(r'\s+\d+$', '', step_name)  # Remove " 0", " 23", etc. from end
            feature_type = re.sub(r'\s+layer\s+', ' ', feature_type)  # Replace " layer " with single space
            feature_type = feature_type.strip()  # Clean up any extra whitespace
            
            metrics = {
                'Relative L1': rel_l1,
                'Relative L2': rel_l2,
                'Cosine Similarity': cosine_sim,
                'RMSE': rmse,
                'Max Error': max_error
            }
            
            features_data[feature_type][layer_num] = metrics
    
    return features_data

def plot_feature_across_layers(feature_name, layer_metrics, output_dir):
    """
    Create a plot for a single feature showing how errors evolve across all layers.
    
    Args:
        feature_name: Name of the feature/step
        layer_metrics: Dictionary of {layer_num: metrics}
        output_dir: Directory to save the plot
    """
    if not layer_metrics:
        return
    
    # Sort layers and extract data
    sorted_layers = sorted(layer_metrics.keys())
    
    rel_l1 = [layer_metrics[layer]['Relative L1'] for layer in sorted_layers]
    rel_l2 = [layer_metrics[layer]['Relative L2'] for layer in sorted_layers]
    cosine_sim = [layer_metrics[layer]['Cosine Similarity'] for layer in sorted_layers]
    rmse = [layer_metrics[layer]['RMSE'] for layer in sorted_layers]
    max_error = [layer_metrics[layer]['Max Error'] for layer in sorted_layers]
    
    # Convert cosine similarity to error
    cosine_error = [1.0 - cs for cs in cosine_sim]
    
    # Create figure with 5 subplots (2x3 grid, using 5)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'{feature_name} - Error Metrics Across All Layers', 
                 fontsize=16, fontweight='bold')
    
    # Flatten axes for easier indexing
    axes = axes.flatten()
    
    # Plot 1: Relative L1
    axes[0].plot(sorted_layers, rel_l1, marker='o', linewidth=2, markersize=6, color='steelblue')
    axes[0].set_title('Relative L1 Error', fontweight='bold', fontsize=12)
    axes[0].set_xlabel('Layer Number', fontsize=10)
    axes[0].set_ylabel('Error Value', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(sorted_layers)
    
    # Plot 2: Relative L2
    axes[1].plot(sorted_layers, rel_l2, marker='s', linewidth=2, markersize=6, color='coral')
    axes[1].set_title('Relative L2 Error', fontweight='bold', fontsize=12)
    axes[1].set_xlabel('Layer Number', fontsize=10)
    axes[1].set_ylabel('Error Value', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(sorted_layers)
    
    # Plot 3: Cosine Similarity Error
    axes[2].plot(sorted_layers, cosine_error, marker='^', linewidth=2, markersize=6, color='mediumseagreen')
    axes[2].set_title('Cosine Similarity Error (1 - Cosine Similarity)', fontweight='bold', fontsize=12)
    axes[2].set_xlabel('Layer Number', fontsize=10)
    axes[2].set_ylabel('Error Value', fontsize=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xticks(sorted_layers)
    # Use log scale only if all values are positive
    if all(ce > 0 for ce in cosine_error):
        axes[2].set_yscale('log')
    axes[2].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)  # Add zero reference line
    
    # Plot 4: RMSE
    axes[3].plot(sorted_layers, rmse, marker='d', linewidth=2, markersize=6, color='mediumpurple')
    axes[3].set_title('RMSE (Root Mean Square Error)', fontweight='bold', fontsize=12)
    axes[3].set_xlabel('Layer Number', fontsize=10)
    axes[3].set_ylabel('Error Value', fontsize=10)
    axes[3].grid(True, alpha=0.3)
    axes[3].set_xticks(sorted_layers)
    
    # Plot 5: Max Error
    axes[4].plot(sorted_layers, max_error, marker='*', linewidth=2, markersize=8, color='crimson')
    axes[4].set_title('Maximum Error', fontweight='bold', fontsize=12)
    axes[4].set_xlabel('Layer Number', fontsize=10)
    axes[4].set_ylabel('Error Value', fontsize=10)
    axes[4].grid(True, alpha=0.3)
    axes[4].set_xticks(sorted_layers)
    
    # Hide the 6th subplot (not needed)
    axes[5].axis('off')
    
    plt.tight_layout()
    
    # Create a safe filename from feature name
    safe_feature_name = feature_name.replace(' ', '_').replace('/', '_')
    output_path = output_dir / f'{safe_feature_name}_across_layers.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved plot for "{feature_name}" to {output_path}')
    plt.close()

def main():
    # Paths
    # log_file = Path(__file__).parent.parent.parent / 'build' / 'hostQwen3VLPrefillHelp' / 'out.log'


    log_name ='out_full_fp_no_deepstack.log'
    log_name = "out_full_fp_no_deepstack_start_1_no_acc.log"
    log_name = "out_full_fp_no_deepstack_start_9.log"
    log_name = "out_full_fp_no_deepstack_start_11.log"   
    log_name = "ouit_full_fp_no_deepstack_avx.log"
    log_name = "outfull_fp_no_deepstack_start_0.log"
    log_name = "out_bfp_no_mm_emulation_npu_attn.log"
    log_name = "out_bfp_mm_emulation_npu_attn.log"
    log_name = "out_bfp_mm_emulation_npu_attn_no_accumulate_error.log"
    log_file = Path(log_name)
    output_dir = Path(__file__).parent / f'{log_name[:-4]}_plots'
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)

    print(f'Reading log file: {log_file}')
    
    # Parse log file
    features_data = parse_log_file(log_file)
    
    print(f'Found {len(features_data)} unique features/steps')
    print('\nFeatures found:')
    for i, feature in enumerate(sorted(features_data.keys()), 1):
        num_layers = len(features_data[feature])
        print(f'  {i}. {feature} ({num_layers} layers)')
    
    # Create plots for each feature
    print('\nGenerating plots...')
    for feature_name in sorted(features_data.keys()):
        print(f'Processing feature: {feature_name}...')
        plot_feature_across_layers(feature_name, features_data[feature_name], output_dir)
    
    print(f'\nAll plots saved to: {output_dir}')
    print(f'Total plots created: {len(features_data)}')

if __name__ == '__main__':
    main()
