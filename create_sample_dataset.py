"""
Script to create multiple sample car sales datasets for testing
Creates 5 different datasets and saves them to the uploads folder
"""
import pandas as pd
import numpy as np
import random
import os

# Create uploads folder if it doesn't exist
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print(f"Created {UPLOAD_FOLDER} folder")

# Sample car models for different datasets
car_models_datasets = {
    1: [
        'Toyota Camry', 'Honda Civic', 'Ford Mustang', 'Chevrolet Silverado',
        'BMW 3 Series', 'Mercedes C-Class', 'Audi A4', 'Volkswagen Jetta',
        'Nissan Altima', 'Hyundai Elantra', 'Kia Optima', 'Mazda CX-5'
    ],
    2: [
        'Tesla Model 3', 'Tesla Model Y', 'Toyota Prius', 'Honda Accord',
        'Ford F-150', 'Chevrolet Tahoe', 'Jeep Wrangler', 'Ram 1500',
        'Subaru Outback', 'Toyota RAV4', 'Honda CR-V', 'Nissan Rogue'
    ],
    3: [
        'Porsche 911', 'Porsche Cayenne', 'Ferrari F8', 'Lamborghini Huracan',
        'Aston Martin DB11', 'McLaren 720S', 'Bentley Continental', 'Rolls-Royce Phantom',
        'Maserati Ghibli', 'Jaguar F-Type', 'Audi R8', 'BMW M5'
    ],
    4: [
        'Toyota Corolla', 'Honda Fit', 'Mazda 3', 'Hyundai Accent',
        'Kia Rio', 'Nissan Versa', 'Chevrolet Spark', 'Ford Fiesta',
        'Volkswagen Golf', 'Subaru Impreza', 'Mitsubishi Mirage', 'Fiat 500'
    ],
    5: [
        'Ford Transit', 'Mercedes Sprinter', 'Chevrolet Express', 'Ram ProMaster',
        'Nissan NV200', 'Toyota Hiace', 'Volkswagen Crafter', 'Iveco Daily',
        'Isuzu N-Series', 'Freightliner Sprinter', 'GMC Savana', 'Ford E-Series'
    ]
}

# Sample brands
brands = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'BMW', 'Mercedes', 
          'Audi', 'Volkswagen', 'Nissan', 'Hyundai', 'Kia', 'Mazda', 
          'Subaru']

# Fuel types
fuel_types = ['Petrol', 'Diesel', 'Hybrid', 'Electric']

# Transmission types
transmissions = ['Manual', 'Automatic', 'CVT']

# Dataset configurations
dataset_configs = [
    {
        'name': 'sample_car_sales.csv',
        'seed': 42,
        'samples': 500,
        'models': car_models_datasets[1],
        'base_sales': 1000,
        'base_price': 20000
    },
    {
        'name': 'sample_electric_suv_sales.csv',
        'seed': 123,
        'samples': 350,
        'models': car_models_datasets[2],
        'base_sales': 800,
        'base_price': 35000
    },
    {
        'name': 'sample_luxury_car_sales.csv',
        'seed': 456,
        'samples': 200,
        'models': car_models_datasets[3],
        'base_sales': 150,
        'base_price': 80000
    },
    {
        'name': 'sample_compact_car_sales.csv',
        'seed': 789,
        'samples': 600,
        'models': car_models_datasets[4],
        'base_sales': 1200,
        'base_price': 18000
    },
    {
        'name': 'sample_commercial_vehicle_sales.csv',
        'seed': 321,
        'samples': 400,
        'models': car_models_datasets[5],
        'base_sales': 600,
        'base_price': 45000
    }
]

def generate_dataset(config):
    """Generate a single dataset based on configuration"""
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    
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
    
    for i in range(config['samples']):
        model = random.choice(config['models'])
        brand = model.split()[0]
        
        # Sales depends on various factors
        base_sales = config['base_sales']
        
        # High-end brands tend to have lower sales volume
        if brand in ['BMW', 'Mercedes', 'Audi', 'Porsche', 'Ferrari', 'Lamborghini', 
                     'Aston Martin', 'McLaren', 'Bentley', 'Rolls-Royce', 'Maserati', 'Jaguar']:
            base_sales = max(100, base_sales // 2)
        
        # Add some randomness
        sales = int(base_sales + np.random.normal(0, base_sales * 0.2))
        sales = max(50, sales)  # Minimum 50 sales
        
        # Engine CC
        engine_cc = random.choice([1200, 1500, 1800, 2000, 2400, 3000, 3500, 4000, 5000])
        
        # Price depends on engine size and brand
        base_price = config['base_price']
        if brand in ['BMW', 'Mercedes', 'Audi', 'Porsche', 'Ferrari', 'Lamborghini',
                     'Aston Martin', 'McLaren', 'Bentley', 'Rolls-Royce', 'Maserati', 'Jaguar']:
            base_price = 80000
        
        price = base_price + (engine_cc * 5) + np.random.normal(0, base_price * 0.15)
        price = max(10000, price)
        
        # Year
        year = random.choice([2018, 2019, 2020, 2021, 2022, 2023, 2024])
        
        # Fuel type (more electric for certain datasets)
        if 'electric' in config['name'].lower() or 'luxury' in config['name'].lower():
            fuel_type = random.choice(['Electric', 'Hybrid', 'Petrol', 'Diesel'])
        else:
            fuel_type = random.choice(fuel_types)
        
        # Transmission
        transmission = random.choice(transmissions)
        
        # Mileage (km/L or miles/gallon)
        if fuel_type == 'Electric':
            mileage = 100 + np.random.normal(0, 20)  # Higher for electric
        elif fuel_type == 'Hybrid':
            mileage = 25 + np.random.normal(0, 5)
        else:
            mileage = 15 + np.random.normal(0, 3)
        mileage = max(10, mileage)
        
        data['Model'].append(model)
        data['Brand'].append(brand)
        data['Sales'].append(sales)
        data['Engine_CC'].append(engine_cc)
        data['Price'].append(int(price))
        data['Year'].append(year)
        data['Fuel_Type'].append(fuel_type)
        data['Transmission'].append(transmission)
        data['Mileage'].append(round(mileage, 2))
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to uploads folder
    filepath = os.path.join(UPLOAD_FOLDER, config['name'])
    df.to_csv(filepath, index=False)
    
    return df, filepath

# Generate all datasets
print("=" * 60)
print("Creating 5 sample car sales datasets...")
print("=" * 60)

datasets_created = []

for i, config in enumerate(dataset_configs, 1):
    print(f"\n[{i}/5] Creating {config['name']}...")
    df, filepath = generate_dataset(config)
    datasets_created.append({
        'filename': config['name'],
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
print(f"\n✅ All {len(datasets_created)} datasets created successfully in '{UPLOAD_FOLDER}' folder!")

