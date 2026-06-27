import os
import geopandas as gpd
import pandas as pd
from collections import Counter

def run_geojson_eda(folder_path, class_column=None):
    """
    Scans a directory of GeoJSON files, aggregates geometry properties, 
    and prints a detailed class breakdown for exploratory data analysis.
    """
    geojson_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.geojson')]
    
    if not geojson_files:
        print(f"No GeoJSON files found in directory: '{folder_path}'")
        return

    print(f"Found {len(geojson_files)} GeoJSON files. Beginning aggregation...")
    
    all_dfs = []
    all_columns = set()

    # 1. Load and aggregate all files safely
    for file_name in geojson_files:
        file_path = os.path.join(folder_path, file_name)
        try:
            gdf = gpd.read_file(file_path)
            if gdf.empty:
                print(f"Warning: '{file_name}' is empty. Skipping.")
                continue
                
            # Track which file each feature came from for deep-dive tracking
            gdf['source_file'] = file_name
            all_dfs.append(gdf)
            
            # Record column names to help the user identify their label column
            for col in gdf.columns:
                if col != 'geometry' and col != 'source_file':
                    all_columns.add(col)
                    
        except Exception as e:
            print(f"Error reading '{file_name}': {e}")

    if not all_dfs:
        print("No valid geometric data could be read from the files.")
        return

    # Combine into a single master GeoDataFrame
    master_gdf = pd.concat(all_dfs, ignore_index=True)
    total_features = len(master_gdf)
    
    print("\n" + "="*50)
    print("GEOJSON EXPLORATORY DATA ANALYSIS SUMMARY")
    print("="*50)
    print(f"  Total Files Analyzed: {len(geojson_files)}")
    print(f"  Total Vector Polygons/Features: {total_features}")
    print(f"  Available Attribute Columns: {list(all_columns)}")
    print("-"*50)

    # 2. Automatically attempt to guess the class column if not provided
    common_class_names = ['class', 'label', 'category', 'classname', 'type', 'id']
    if class_column is None:
        for guess in common_class_names:
            # Case-insensitive column matching
            matched_cols = [c for c in all_columns if c.lower() == guess]
            if matched_cols:
                class_column = matched_cols[0]
                print(f"Auto-detected target property column: '{class_column}'")
                break

    # If auto-detect fails and no column is given, show info and stop
    if class_column not in master_gdf.columns:
        print(f"Could not reliably determine the class label column.")
        print(f"Please explicitly pass one of the available columns to the function:")
        print(f"Example: run_geojson_eda(folder_path, class_column='your_column_name')")
        return

    # 3. Class Breakdown Calculations
    print(f"\nClass Distribution Analysis (Column: '{class_column}'):")
    
    # Fill missing values to prevent grouping crashes
    master_gdf[class_column] = master_gdf[class_column].fillna("MISSING/NULL")
    
    # Calculate counts and percentage distribution
    class_counts = master_gdf[class_column].value_counts()
    distinct_classes = len(class_counts)
    
    print(f"Distinct Classes Found: {distinct_classes}\n")
    
    # Print formatted text table for presentation/terminal logs
    print(f"{'Class Label':<25} | {'Polygon Count':<15} | {'Percentage':<10}")
    print("-"*56)
    for cls, count in class_counts.items():
        percentage = (count / total_features) * 100
        print(f"{str(cls):<25} | {count:<15} | {percentage:.2f}%")
        
    print("-"*56)

    # 4. Cross-file structural consistency check
    print("\nFile Consistency Check:")
    files_per_class = master_gdf.groupby(class_column)['source_file'].nunique()
    for cls, file_count in files_per_class.items():
        print(f"  Class '{cls}' appears across {file_count}/{len(geojson_files)} files.")

if __name__ == "__main__":
    TARGET_FOLDER = r"feature_layers\feature_layers\GeoJSON" 
    run_geojson_eda(TARGET_FOLDER)