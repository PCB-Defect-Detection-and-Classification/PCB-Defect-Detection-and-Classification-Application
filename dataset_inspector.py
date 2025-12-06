"""
Dataset Inspector Utility
Provides detailed analysis of the PCB defect dataset structure.
"""

import os
from pathlib import Path
import yaml
import json
from collections import Counter

def inspect_dataset(dataset_path: str = "pcb-defect-dataset"):
    """Comprehensive dataset inspection."""
    dataset_path = Path(dataset_path)
    
    print("=" * 70)
    print("COMPREHENSIVE DATASET INSPECTION")
    print("=" * 70)
    
    # Load configuration
    yaml_path = dataset_path / "data.yaml"
    config = {}
    if yaml_path.exists():
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        print("\n✓ Configuration loaded from data.yaml")
        print(f"  Defect types: {len(config.get('names', {}))}")
    else:
        print("\n✗ data.yaml not found")
    
    # Analyze each split
    stats = {}
    for split in ['train', 'val', 'test']:
        print(f"\n{'='*70}")
        print(f"Analyzing {split.upper()} split")
        print('='*70)
        
        images_dir = dataset_path / split / "images"
        labels_dir = dataset_path / split / "labels"
        
        stats[split] = {
            'images': [],
            'labels': [],
            'defect_distribution': Counter(),
            'missing_labels': [],
            'missing_images': []
        }
        
        # Get all images
        if images_dir.exists():
            image_files = sorted(images_dir.glob("*.jpg"))
            stats[split]['total_images'] = len(image_files)
            
            for img_path in image_files:
                img_name = img_path.stem
                stats[split]['images'].append(img_name)
                
                # Check corresponding label
                label_path = labels_dir / f"{img_name}.txt"
                if not label_path.exists():
                    stats[split]['missing_labels'].append(img_name)
                
                # Extract defect type from filename
                parts = img_name.split('_')
                for part in parts:
                    if part in ['mouse_bite', 'spur', 'missing_hole', 'short', 
                               'open_circuit', 'spurious_copper']:
                        stats[split]['defect_distribution'][part] += 1
                        break
        else:
            stats[split]['total_images'] = 0
            print(f"  ✗ Images directory not found: {images_dir}")
        
        # Get all labels
        if labels_dir.exists():
            label_files = sorted(labels_dir.glob("*.txt"))
            stats[split]['total_labels'] = len(label_files)
            
            for label_path in label_files:
                label_name = label_path.stem
                stats[split]['labels'].append(label_name)
                
                # Check corresponding image
                img_path = images_dir / f"{label_name}.jpg"
                if not img_path.exists():
                    stats[split]['missing_images'].append(label_name)
        else:
            stats[split]['total_labels'] = 0
            print(f"  ✗ Labels directory not found: {labels_dir}")
        
        # Print statistics
        print(f"\n  Total Images: {stats[split]['total_images']}")
        print(f"  Total Labels: {stats[split]['total_labels']}")
        print(f"  Missing Labels: {len(stats[split]['missing_labels'])}")
        print(f"  Missing Images: {len(stats[split]['missing_images'])}")
        
        if stats[split]['defect_distribution']:
            print(f"\n  Defect Distribution:")
            for defect_type, count in stats[split]['defect_distribution'].most_common():
                print(f"    {defect_type}: {count}")
        
        # Sample some filenames
        if stats[split]['images']:
            print(f"\n  Sample Image Names:")
            for name in stats[split]['images'][:5]:
                print(f"    {name}")
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    total_images = sum(s['total_images'] for s in stats.values())
    total_labels = sum(s['total_labels'] for s in stats.values())
    
    print(f"\nTotal Images Across All Splits: {total_images}")
    print(f"Total Labels Across All Splits: {total_labels}")
    
    # Save detailed statistics
    output_file = Path("milestone1_outputs") / "detailed_dataset_stats.json"
    output_file.parent.mkdir(exist_ok=True)
    
    # Convert Counter to dict for JSON serialization
    for split in stats:
        stats[split]['defect_distribution'] = dict(stats[split]['defect_distribution'])
    
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n✓ Detailed statistics saved to: {output_file}")
    
    return stats

if __name__ == "__main__":
    inspect_dataset()

