from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error
import os
import json
import urllib.parse
import time

app = Flask(__name__)
CORS(app)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def read_dataframe(filepath):
    """Read CSV or Excel file into pandas DataFrame"""
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'csv':
        return pd.read_csv(filepath)
    elif ext in ['xlsx', 'xls']:
        return pd.read_excel(filepath, engine='openpyxl' if ext == 'xlsx' else 'xlrd')
    else:
        raise ValueError(f'Unsupported file format: {ext}')

def prepare_data(df, target_column):
    """Prepare data for linear regression"""
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Handle categorical columns
    label_encoders = {}
    X_encoded = X.copy()
    
    for col in X_encoded.columns:
        if X_encoded[col].dtype == 'object':
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
            label_encoders[col] = le
    
    # Handle missing values
    X_encoded = X_encoded.fillna(X_encoded.mean())
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    
    return X_scaled, y, label_encoders, scaler

def analyze_sales(df, model_column, sales_column):
    """Analyze which car models have the highest sales"""
    # Group by model and sum sales
    model_sales = df.groupby(model_column)[sales_column].agg(['sum', 'mean', 'count']).reset_index()
    model_sales.columns = ['model', 'total_sales', 'avg_sales', 'transaction_count']
    
    # Sort by total sales descending
    model_sales = model_sales.sort_values('total_sales', ascending=False)
    
    # Calculate percentage contribution
    total_all_sales = model_sales['total_sales'].sum()
    model_sales['sales_percentage'] = (model_sales['total_sales'] / total_all_sales * 100).round(2)
    
    return model_sales.to_dict('records')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Flask server is running'})

@app.route('/api/files', methods=['GET'])
def list_files():
    """List all uploaded files"""
    try:
        files = []
        if os.path.exists(app.config['UPLOAD_FOLDER']):
            for filename in os.listdir(app.config['UPLOAD_FOLDER']):
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                if os.path.isfile(filepath) and allowed_file(filename):
                    file_stat = os.stat(filepath)
                    files.append({
                        'filename': filename,
                        'size': file_stat.st_size,
                        'modified': file_stat.st_mtime,
                        'extension': filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
                    })
        
        # Sort by modified time (newest first)
        files.sort(key=lambda x: x['modified'], reverse=True)
        
        return jsonify({'files': files}), 200
    except Exception as e:
        return jsonify({'error': f'Error listing files: {str(e)}'}), 500

@app.route('/api/files/<filename>', methods=['GET'])
def get_file_details(filename):
    """Get details and preview of a specific file"""
    try:
        # Security check - prevent directory traversal
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'error': 'Invalid filename'}), 400
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        if not allowed_file(filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Read file
        df = read_dataframe(filepath)
        
        # Get preview rows (first 50 rows)
        preview_rows = min(50, len(df))
        
        return jsonify({
            'filename': filename,
            'rows': len(df),
            'columns': df.columns.tolist(),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'sample_data': df.head(preview_rows).to_dict('records'),
            'file_size': os.stat(filepath).st_size
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Error reading file: {str(e)}'}), 500

@app.route('/api/upload', methods=['POST'])
def upload_dataset():
    """Upload and validate dataset"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only CSV and Excel files (.xlsx, .xls) are allowed'}), 400
        
        # Handle duplicate filenames by appending timestamp
        filename = file.filename
        name, ext = os.path.splitext(filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # If file exists, append timestamp
        if os.path.exists(filepath):
            timestamp = int(time.time())
            filename = f"{name}_{timestamp}{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        file.save(filepath)
        
        # Read and validate file (CSV or Excel)
        try:
            df = read_dataframe(filepath)
        except Exception as e:
            os.remove(filepath)  # Remove invalid file
            return jsonify({'error': f'Error reading file: {str(e)}'}), 400
        
        # Return dataset info
        return jsonify({
            'message': 'File uploaded successfully',
            'filename': filename,
            'rows': len(df),
            'columns': df.columns.tolist(),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'sample_data': df.head(10).to_dict('records')
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train linear regression model and analyze car sales"""
    try:
        data = request.json
        filename = data.get('filename')
        target_column = data.get('target_column')
        model_column = data.get('model_column')  # Column identifying car model
        
        if not filename or not target_column:
            return jsonify({'error': 'Filename and target column are required'}), 400
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        # Load dataset
        df = pd.read_csv(filepath)
        
        if target_column not in df.columns:
            return jsonify({'error': f'Target column "{target_column}" not found in dataset'}), 400
        
        # Prepare data for training
        X, y, label_encoders, scaler = prepare_data(df, target_column)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train linear regression model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # Analyze which car models have highest sales
        sales_analysis = []
        if model_column and model_column in df.columns:
            sales_analysis = analyze_sales(df, model_column, target_column)
        else:
            # If no model column specified, analyze overall data
            sales_analysis = [{
                'model': 'Overall',
                'total_sales': float(y.sum()),
                'avg_sales': float(y.mean()),
                'transaction_count': len(y),
                'sales_percentage': 100.0
            }]
        
        # Get feature importance (coefficients)
        feature_names = [col for col in df.columns if col != target_column]
        feature_importance = {}
        if len(model.coef_) == len(feature_names):
            for i, feature in enumerate(feature_names):
                feature_importance[feature] = float(model.coef_[i])
        
        return jsonify({
            'message': 'Model trained successfully',
            'model_performance': {
                'r2_score': float(r2),
                'mse': float(mse),
                'rmse': float(rmse)
            },
            'sales_analysis': sales_analysis,
            'top_performing_models': sales_analysis[:10],  # Top 10 models
            'feature_importance': feature_importance,
            'model_summary': {
                'total_samples': len(df),
                'training_samples': len(X_train),
                'test_samples': len(X_test)
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Error training model: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions using trained model"""
    try:
        data = request.json
        filename = data.get('filename')
        target_column = data.get('target_column')
        features = data.get('features')  # Dictionary of feature values
        
        if not filename or not target_column or not features:
            return jsonify({'error': 'Filename, target column, and features are required'}), 400
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found. Please upload the dataset first'}), 404
        
        # Load dataset to get structure (CSV or Excel)
        df = read_dataframe(filepath)
        
        # Prepare data (same as training)
        X, y, label_encoders, scaler = prepare_data(df, target_column)
        
        # Train model on full dataset
        model = LinearRegression()
        model.fit(X, y)
        
        # Prepare features for prediction
        feature_df = pd.DataFrame([features])
        
        # Encode categorical features if they exist
        for col in feature_df.columns:
            if col in label_encoders:
                feature_df[col] = label_encoders[col].transform([str(features[col])])[0]
        
        # Scale features
        feature_scaled = scaler.transform(feature_df)
        
        # Predict
        prediction = model.predict(feature_scaled)[0]
        
        return jsonify({
            'prediction': float(prediction),
            'features': features
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Error making prediction: {str(e)}'}), 500

@app.route('/api/dashboard/<filename>', methods=['GET'])
def get_dashboard_data(filename):
    """Get detailed dashboard analytics for a file"""
    try:
        # Security check - prevent directory traversal
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'error': 'Invalid filename'}), 400
        
        # URL decode filename
        filename = urllib.parse.unquote(filename)
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        if not allowed_file(filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Load dataset
        df = read_dataframe(filepath)
        
        # Detect target column (sales column)
        sales_keywords = ['sales', 'sold', 'units', 'quantity', 'volume']
        target_column = None
        for col in df.columns:
            if any(keyword in col.lower() for keyword in sales_keywords):
                target_column = col
                break
        
        if not target_column:
            # If no sales column found, use the first numeric column
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_column = numeric_cols[0]
            else:
                return jsonify({'error': 'No numeric column found for analysis'}), 400
        
        # Detect model column
        model_keywords = ['model', 'name', 'car', 'vehicle']
        model_column = None
        for col in df.columns:
            if any(keyword in col.lower() for keyword in model_keywords):
                model_column = col
                break
        
        # 1. Top selling models analysis
        top_models = []
        if model_column and model_column in df.columns:
            model_sales = df.groupby(model_column)[target_column].agg(['sum', 'mean', 'count']).reset_index()
            model_sales.columns = ['model', 'total_sales', 'avg_sales', 'count']
            model_sales = model_sales.sort_values('total_sales', ascending=False).head(10)
            top_models = model_sales.to_dict('records')
        
        # 2. Correlation matrix with target column
        correlation_data = {}
        numeric_df = df.select_dtypes(include=[np.number])
        
        if target_column in numeric_df.columns:
            correlations = numeric_df.corr()[target_column].sort_values(ascending=False)
            correlations = correlations[correlations.index != target_column]  # Remove self-correlation
            
            correlation_data = {
                'features': correlations.index.tolist(),
                'correlations': correlations.values.tolist(),
                'target': target_column
            }
            
            # Create correlation matrix for heatmap
            corr_matrix = numeric_df.corr()
            correlation_matrix = {
                'features': corr_matrix.columns.tolist(),
                'matrix': corr_matrix.values.tolist()
            }
        else:
            correlation_data = {'features': [], 'correlations': [], 'target': target_column}
            correlation_matrix = {'features': [], 'matrix': []}
        
        # 3. Basic statistics
        stats = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'target_column': target_column,
            'model_column': model_column,
            'total_sales': float(df[target_column].sum()) if target_column in df.columns else 0,
            'avg_sales': float(df[target_column].mean()) if target_column in df.columns else 0,
            'max_sales': float(df[target_column].max()) if target_column in df.columns else 0,
            'min_sales': float(df[target_column].min()) if target_column in df.columns else 0,
        }
        
        # 4. Sales distribution by year (if year column exists)
        year_sales = []
        year_keywords = ['year', 'date', 'time']
        year_column = None
        for col in df.columns:
            if any(keyword in col.lower() for keyword in year_keywords):
                year_column = col
                break
        
        if year_column and year_column in df.columns:
            year_df = df.groupby(year_column)[target_column].agg(['sum', 'mean']).reset_index()
            year_df.columns = ['year', 'total_sales', 'avg_sales']
            year_df = year_df.sort_values('year')
            year_sales = year_df.to_dict('records')
        
        # 5. Brand analysis (if brand column exists)
        brand_sales = []
        brand_keywords = ['brand', 'manufacturer', 'maker', 'company']
        brand_column = None
        for col in df.columns:
            if any(keyword in col.lower() for keyword in brand_keywords):
                brand_column = col
                break
        
        if brand_column and brand_column in df.columns:
            brand_df = df.groupby(brand_column)[target_column].agg(['sum', 'mean']).reset_index()
            brand_df.columns = ['brand', 'total_sales', 'avg_sales']
            brand_df = brand_df.sort_values('total_sales', ascending=False).head(10)
            brand_sales = brand_df.to_dict('records')
        
        # 6. Generate detailed insights and summary
        insights = []
        
        # Top correlated features with sales
        if correlation_data and len(correlation_data['features']) > 0:
            # Get top 5 positive and top 5 negative correlations
            corr_df = pd.DataFrame({
                'feature': correlation_data['features'],
                'correlation': correlation_data['correlations']
            }).sort_values('correlation', ascending=False)
            
            top_positive = corr_df[corr_df['correlation'] > 0].head(3)
            top_negative = corr_df[corr_df['correlation'] < 0].head(3)
            
            # Feature contribution analysis
            feature_contributions = []
            for idx, row in top_positive.iterrows():
                feature_contributions.append({
                    'feature': row['feature'],
                    'correlation': float(row['correlation']),
                    'impact': 'positive',
                    'strength': 'strong' if abs(row['correlation']) > 0.5 else 'moderate' if abs(row['correlation']) > 0.3 else 'weak'
                })
            
            for idx, row in top_negative.iterrows():
                feature_contributions.append({
                    'feature': row['feature'],
                    'correlation': float(row['correlation']),
                    'impact': 'negative',
                    'strength': 'strong' if abs(row['correlation']) > 0.5 else 'moderate' if abs(row['correlation']) > 0.3 else 'weak'
                })
        
        # Top brand insights
        top_brand_insight = None
        if brand_sales and len(brand_sales) > 0:
            top_brand = brand_sales[0]
            # Analyze why this brand sells the most
            top_brand_data = df[df[brand_column] == top_brand['brand']]
            
            # Get average values for top brand
            brand_features = {}
            for col in numeric_df.columns:
                if col != target_column:
                    avg_value = float(top_brand_data[col].mean()) if col in top_brand_data.columns else None
                    overall_avg = float(df[col].mean()) if col in df.columns else None
                    if avg_value is not None and overall_avg is not None:
                        brand_features[col] = {
                            'brand_avg': avg_value,
                            'overall_avg': overall_avg,
                            'difference': avg_value - overall_avg,
                            'percent_diff': ((avg_value - overall_avg) / overall_avg * 100) if overall_avg != 0 else 0
                        }
            
            top_brand_insight = {
                'brand': top_brand['brand'],
                'total_sales': float(top_brand['total_sales']),
                'avg_sales': float(top_brand['avg_sales']),
                'features': brand_features
            }
        
        # Top model insights
        top_model_insight = None
        if top_models and len(top_models) > 0:
            top_model = top_models[0]
            top_model_data = df[df[model_column] == top_model['model']] if model_column else None
            
            top_model_insight = {
                'model': top_model['model'],
                'total_sales': float(top_model['total_sales']),
                'avg_sales': float(top_model['avg_sales']),
                'count': int(top_model['count']),
                'sales_percentage': float((top_model['total_sales'] / df[target_column].sum()) * 100) if df[target_column].sum() > 0 else 0
            }
        
        # Generate summary text insights
        summary_insights = []
        
        if top_brand_insight:
            insight = f"🏆 **{top_brand_insight['brand']}** leads sales with {top_brand_insight['total_sales']:,.0f} total units sold"
            summary_insights.append(insight)
        
        if top_model_insight:
            insight = f"📊 **{top_model_insight['model']}** is the top-selling model, contributing {top_model_insight['sales_percentage']:.1f}% of total sales"
            summary_insights.append(insight)
        
        if feature_contributions and len(feature_contributions) > 0:
            top_feature = max(feature_contributions, key=lambda x: abs(x['correlation']))
            if top_feature['correlation'] > 0:
                insight = f"🔗 **{top_feature['feature']}** has the strongest positive correlation ({top_feature['correlation']:.3f}) with sales - higher {top_feature['feature']} tends to drive more sales"
            else:
                insight = f"🔗 **{top_feature['feature']}** has a negative correlation ({top_feature['correlation']:.3f}) with sales - lower {top_feature['feature']} may increase sales"
            summary_insights.append(insight)
        
        # Year trend insight
        if year_sales and len(year_sales) > 1:
            first_year = year_sales[0]['total_sales']
            last_year = year_sales[-1]['total_sales']
            trend = 'increasing' if last_year > first_year else 'decreasing'
            change_pct = ((last_year - first_year) / first_year * 100) if first_year > 0 else 0
            insight = f"📈 Sales trend is {trend} ({abs(change_pct):.1f}% change from {year_sales[0]['year']} to {year_sales[-1]['year']})"
            summary_insights.append(insight)
        
        return jsonify({
            'top_models': top_models,
            'correlation': correlation_data,
            'correlation_matrix': correlation_matrix,
            'statistics': stats,
            'year_sales': year_sales,
            'brand_sales': brand_sales,
            'feature_contributions': feature_contributions if 'feature_contributions' in locals() else [],
            'top_brand_insight': top_brand_insight,
            'top_model_insight': top_model_insight,
            'summary_insights': summary_insights
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Error generating dashboard: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)

