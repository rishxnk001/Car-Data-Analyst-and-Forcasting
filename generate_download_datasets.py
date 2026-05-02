"""
Script to generate 10 random car sales datasets for download
Creates datasets with varied data in the downloads folder
"""
import pandas as pd
import numpy as np
import random
import os

# Create downloads folder if it doesn't exist
DOWNLOAD_FOLDER = 'downloads'
if not os.path.exists(DOWNLOAD_FOLDER):
    os.makedirs(DOWNLOAD_FOLDER)
    print(f"Created {DOWNLOAD_FOLDER} folder")

# Sample car models
car_models = [
    'Toyota Camry', 'Honda Civic', 'Ford Mustang', 'Chevrolet Silverado',
    'BMW 3 Series', 'Mercedes C-Class', 'Audi A4', 'Volkswagen Jetta',
    'Nissan Altima', 'Hyundai Elantra', 'Kia Optima', 'Mazda CX-5',
    'Subaru Outback', 'Honda Accord', 'Toyota Corolla', 'Ford F-150',
    'Tesla Model 3', 'Tesla Model Y', 'Toyota Prius', 'Honda CR-V',
    'Jeep Wrangler', 'Ram 1500', 'Chevrolet Tahoe', 'Nissan Rogue',
    'Toyota RAV4', 'Mazda 3', 'Hyundai Tucson', 'Kia Sportage',
    'Volkswagen Tiguan', 'Ford Explorer', 'Chevrolet Equinox', 'GMC Sierra'
]

# Sample brands
brands = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'BMW', 'Mercedes', 
          'Audi', 'Volkswagen', 'Nissan', 'Hyundai', 'Kia', 'Mazda', 
          'Subaru', 'Tesla', 'Jeep', 'Ram', 'GMC']

# Fuel types
fuel_types = ['Petrol', 'Diesel', 'Hybrid', 'Electric']

# Transmission types
transmissions = ['Manual', 'Automatic', 'CVT']

def generate_random_dataset(dataset_num, seed):
    """Generate a single random dataset"""
    np.random.seed(seed)
    random.seed(seed)
    
    # Vary the number of samples for each dataset
    n_samples = random.randint(300, 800)
    
    data = {
        'Model': [],
        'Brand': [],
        'Sales': [],
        'Engine_CC': [],
        'Price': [],
        'Year': [],
        'Fuel_Type': [],
        'Transmission': [],
        'Mileage': []
    }
    
    # Select random subset of models for this dataset
    selected_models = random.sample(car_models, min(15, len(car_models)))
    
    for i in range(n_samples):
        model = random.choice(selected_models)
        brand = model.split()[0] if ' ' in model else random.choice(brands)
        
        # Sales with variation
        base_sales = random.randint(200, 2000)
        if brand in ['BMW', 'Mercedes', 'Audi', 'Tesla']:
            base_sales = random.randint(100, 800)
        
        sales = int(base_sales + np.random.normal(0, base_sales * 0.25))
        sales = max(50, sales)
        
        # Engine CC
        engine_cc = random.choice([1200, 1500, 1800, 2000, 2400, 3000, 3500, 4000, 5000])
        
        # Price with variation
        base_price = random.randint(15000, 50000)
        if brand in ['BMW', 'Mercedes', 'Audi', 'Tesla']:
            base_price = random.randint(40000, 80000)
        
        price = base_price + (engine_cc * random.uniform(3, 8)) + np.random.normal(0, base_price * 0.2)
        price = max(10000, int(price))
        
        # Year
        year = random.choice([2018, 2019, 2020, 2021, 2022, 2023, 2024])
        
        # Fuel type
        fuel_type = random.choice(fuel_types)
        
        # Transmission
        transmission = random.choice(transmissions)
        
        # Mileage
        if fuel_type == 'Electric':
            mileage = random.uniform(80, 120)
        elif fuel_type == 'Hybrid':
            mileage = random.uniform(20, 35)
        else:
            mileage = random.uniform(12, 25)
        mileage = round(mileage, 2)
        
        data['Model'].append(model)
        data['Brand'].append(brand)
        data['Sales'].append(sales)
        data['Engine_CC'].append(engine_cc)
        data['Price'].append(price)
        data['Year'].append(year)
        data['Fuel_Type'].append(fuel_type)
        data['Transmission'].append(transmission)
        data['Mileage'].append(mileage)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Shuffle rows for randomness
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    return df

# Generate 10 datasets
print("=" * 60)
print("Generating 10 Random Car Sales Datasets...")
print("=" * 60)

datasets_created = []

for i in range(1, 11):
    # Use different seeds for each dataset
    seed = 42 + (i * 100)
    dataset_name = f'car_sales_dataset_{i:02d}.csv'
    
    print(f"\n[{i}/10] Generating {dataset_name}...")
    
    df = generate_random_dataset(i, seed)
    
    # Save to downloads folder
    filepath = os.path.join(DOWNLOAD_FOLDER, dataset_name)
    df.to_csv(filepath, index=False)
    
    datasets_created.append({
        'filename': dataset_name,
        'rows': len(df),
        'path': filepath
    })
    
    print(f"  ✓ Created: {len(df)} rows, {len(df.columns)} columns")
    print(f"  ✓ Saved to: {filepath}")

print("\n" + "=" * 60)
print("Summary:")
print("=" * 60)
for dataset in datasets_created:
    print(f"  • {dataset['filename']}: {dataset['rows']} rows")
print(f"\n✅ All {len(datasets_created)} datasets created successfully in '{DOWNLOAD_FOLDER}' folder!")
print(f"\n📥 Datasets are ready for download!")

