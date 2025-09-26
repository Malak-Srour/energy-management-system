import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class EnergyDataProcessor:
    """
    Data processing pipeline for Energy Management System datasets
    Handles smart home energy consumption, HomeC augmented, and smart lighting datasets
    """
    
    def __init__(self):
        self.scalers = {}
        self.datasets = {}
        
    def _find_timestamp_column(self, df):
        """Find the timestamp column in the dataframe"""
        # Common timestamp column names
        timestamp_candidates = [
            'Timestamp', 'timestamp', 'TIMESTAMP',
            'DateTime', 'datetime', 'DATETIME', 
            'Date', 'date', 'DATE',
            'Time', 'time', 'TIME',
            'ts', 'TS'
        ]
        
        for col in timestamp_candidates:
            if col in df.columns:
                return col
        
        # If no exact match, look for columns containing these keywords
        for col in df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['time', 'date']):
                return col
        
        # If still no match, use the first column if it looks like a timestamp
        if len(df.columns) > 0:
            first_col = df.columns[0]
            # Try to parse first few values to see if they're timestamps
            try:
                pd.to_datetime(df[first_col].head(5))
                return first_col
            except:
                pass
        
        return None
    
    def _convert_timestamp(self, df, timestamp_col):
        """Convert timestamp column to datetime with error handling"""
        if timestamp_col is None:
            print("No timestamp column found, creating artificial timestamps")
            df['Timestamp'] = pd.date_range('2024-01-01', periods=len(df), freq='H')
            return df
        
        try:
            # Try different datetime formats
            df['Timestamp'] = pd.to_datetime(df[timestamp_col], errors='coerce')
            
            # If coercion failed, try common formats
            if df['Timestamp'].isna().all():
                formats_to_try = [
                    '%Y-%m-%d %H:%M:%S',
                    '%d/%m/%Y %H:%M',
                    '%m/%d/%Y %H:%M',
                    '%Y-%m-%d',
                    '%d/%m/%Y',
                    '%m/%d/%Y'
                ]
                
                for fmt in formats_to_try:
                    try:
                        df['Timestamp'] = pd.to_datetime(df[timestamp_col], format=fmt)
                        print(f"Successfully parsed timestamps using format: {fmt}")
                        break
                    except:
                        continue
            
            # If still failed, create artificial timestamps
            if df['Timestamp'].isna().all():
                print("Could not parse timestamps, creating artificial ones")
                df['Timestamp'] = pd.date_range('2024-01-01', periods=len(df), freq='H')
            
            # Remove the original timestamp column if it's different from 'Timestamp'
            if timestamp_col != 'Timestamp' and timestamp_col in df.columns:
                df = df.drop(columns=[timestamp_col])
                
        except Exception as e:
            print(f"Error converting timestamp: {e}")
            print("Creating artificial timestamps")
            df['Timestamp'] = pd.date_range('2024-01-01', periods=len(df), freq='H')
        
        return df

    def load_smart_home_data(self, filepath='./datasets/smart_home_energy_consumption_large.csv'):
        """Load and preprocess smart home energy consumption dataset"""
        try:
            df = pd.read_csv(filepath)
            print(f"Loaded smart home data: {df.shape}")
            print(f"Columns found: {list(df.columns)}")
            
            # Find and convert timestamp column
            timestamp_col = self._find_timestamp_column(df)
            print(f"Using timestamp column: {timestamp_col}")
            df = self._convert_timestamp(df, timestamp_col)
            
            # Extract time features
            df['hour'] = df['Timestamp'].dt.hour
            df['day_of_week'] = df['Timestamp'].dt.dayofweek
            df['month'] = df['Timestamp'].dt.month
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            
            # Calculate total power if not present
            if 'Total Power' not in df.columns:
                # Look for power-related columns
                power_patterns = ['kW', 'power', 'Power', 'watt', 'Watt']
                power_cols = []
                
                for col in df.columns:
                    if any(pattern in col for pattern in power_patterns):
                        power_cols.append(col)
                
                if power_cols:
                    # Convert to numeric and handle errors
                    for col in power_cols:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        df[col].fillna(0, inplace=True)
                    
                    df['Total Power'] = df[power_cols].sum(axis=1)
                    print(f"Created Total Power from columns: {power_cols}")
                else:
                    # Create a sample total power column
                    df['Total Power'] = np.random.normal(3.0, 1.0, len(df)).clip(0, 10)
                    print("Created sample Total Power column")
            
            self.datasets['smart_home'] = df
            print("Smart home data processed successfully")
            return df
            
        except Exception as e:
            print(f"Error loading smart home data: {e}")
            # Create sample data for demonstration
            return self._create_sample_smart_home_data()
    
    def load_homec_data(self, filepath='./datasets/HomeC_augmented.csv'):
        """Load and preprocess HomeC augmented dataset"""
        try:
            df = pd.read_csv(filepath)
            print(f"Loaded HomeC data: {df.shape}")
            print(f"Columns found: {list(df.columns)}")
            
            # Find and convert timestamp column
            timestamp_col = self._find_timestamp_column(df)
            print(f"Using timestamp column: {timestamp_col}")
            df = self._convert_timestamp(df, timestamp_col)
            
            # Extract time features
            df['hour'] = df['Timestamp'].dt.hour
            df['day_of_week'] = df['Timestamp'].dt.dayofweek
            df['month'] = df['Timestamp'].dt.month
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            
            # Handle weather features
            weather_cols = ['temperature', 'humidity', 'wind_speed', 'cloud_cover']
            for col in weather_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    df[col].fillna(df[col].mean(), inplace=True)
            
            self.datasets['homec'] = df
            print("HomeC data processed successfully")
            return df
            
        except Exception as e:
            print(f"Error loading HomeC data: {e}")
            return self._create_sample_homec_data()
    
    def load_lighting_data(self, filepath='./datasets/smart_lighting_dataset_2024.csv'):
        """Load and preprocess smart lighting dataset"""
        try:
            df = pd.read_csv(filepath)
            print(f"Loaded lighting data: {df.shape}")
            print(f"Columns found: {list(df.columns)}")
            
            # Find and convert timestamp column
            timestamp_col = self._find_timestamp_column(df)
            print(f"Using timestamp column: {timestamp_col}")
            df = self._convert_timestamp(df, timestamp_col)
            
            # Extract time features
            df['hour'] = df['Timestamp'].dt.hour
            df['day_of_week'] = df['Timestamp'].dt.dayofweek
            df['month'] = df['Timestamp'].dt.month
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            
            # Process lighting features
            if 'adjusted_light_intensity' in df.columns:
                df['light_intensity_normalized'] = pd.to_numeric(df['adjusted_light_intensity'], errors='coerce') / 100.0
                df['light_intensity_normalized'].fillna(0.5, inplace=True)
            
            self.datasets['lighting'] = df
            print("Lighting data processed successfully")
            return df
            
        except Exception as e:
            print(f"Error loading lighting data: {e}")
            return self._create_sample_lighting_data()
    
    def _create_sample_smart_home_data(self):
        """Create sample smart home data for demonstration"""
        print("Creating sample smart home data...")
        dates = pd.date_range('2024-01-01', periods=8760, freq='H')  # 1 year hourly
        
        np.random.seed(42)
        data = {
            'Timestamp': dates,
            'Fan (kW)': np.random.normal(0.5, 0.2, len(dates)).clip(0, 2),
            'PC (kW)': np.random.normal(0.3, 0.1, len(dates)).clip(0, 1),
            'Air (kW)': np.random.normal(2.0, 0.8, len(dates)).clip(0, 5),
            'Light (kW)': np.random.normal(0.2, 0.1, len(dates)).clip(0, 0.8),
            'TV (kW)': np.random.normal(0.15, 0.05, len(dates)).clip(0, 0.5)
        }
        
        df = pd.DataFrame(data)
        df['Total Power'] = df[['Fan (kW)', 'PC (kW)', 'Air (kW)', 'Light (kW)', 'TV (kW)']].sum(axis=1)
        
        # Add time features
        df['hour'] = df['Timestamp'].dt.hour
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['month'] = df['Timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        self.datasets['smart_home'] = df
        return df
    
    def _create_sample_homec_data(self):
        """Create sample HomeC data for demonstration"""
        print("Creating sample HomeC data...")
        dates = pd.date_range('2024-01-01', periods=8760, freq='H')
        
        np.random.seed(42)
        data = {
            'Timestamp': dates,
            'temperature': np.random.normal(22, 5, len(dates)),
            'humidity': np.random.normal(50, 15, len(dates)).clip(0, 100),
            'wind_speed': np.random.exponential(2, len(dates)),
            'cloud_cover': np.random.uniform(0, 100, len(dates)),
            'gen_Sol': np.random.exponential(1.5, len(dates)),
            'Dishwasher': np.random.normal(1.2, 0.3, len(dates)).clip(0, 3),
            'Fridge': np.random.normal(0.8, 0.2, len(dates)).clip(0, 2),
            'Water_Heater': np.random.normal(3.0, 1.0, len(dates)).clip(0, 6),
            'Air_Conditioning': np.random.normal(2.5, 1.2, len(dates)).clip(0, 8)
        }
        
        df = pd.DataFrame(data)
        
        # Add time features
        df['hour'] = df['Timestamp'].dt.hour
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['month'] = df['Timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        self.datasets['homec'] = df
        return df
    
    def _create_sample_lighting_data(self):
        """Create sample lighting data for demonstration"""
        print("Creating sample lighting data...")
        dates = pd.date_range('2024-01-01', periods=8760, freq='H')
        
        np.random.seed(42)
        data = {
            'Timestamp': dates,
            'temperature': np.random.normal(22, 5, len(dates)),
            'humidity': np.random.normal(50, 15, len(dates)).clip(0, 100),
            'cloud_cover': np.random.uniform(0, 100, len(dates)),
            'adjusted_light_intensity': np.random.uniform(0, 100, len(dates)),
            'energy_consumption': np.random.normal(0.2, 0.1, len(dates)).clip(0, 0.8),
            'lighting_action_class': np.random.choice(['low', 'medium', 'high'], len(dates))
        }
        
        df = pd.DataFrame(data)
        df['light_intensity_normalized'] = df['adjusted_light_intensity'] / 100.0
        
        # Add time features
        df['hour'] = df['Timestamp'].dt.hour
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['month'] = df['Timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        self.datasets['lighting'] = df
        return df
    
    def prepare_sequences(self, data, target_col, sequence_length=24, features=None):
        """Prepare sequential data for time series models"""
        if features is None:
            features = [col for col in data.columns if col not in ['Timestamp', target_col]]
        
        # Filter features that actually exist in the data
        available_features = [f for f in features if f in data.columns]
        if len(available_features) != len(features):
            print(f"Warning: Some features not found. Using: {available_features}")
        features = available_features
        
        numeric_features = []
        for feature in features:
            if data[feature].dtype in ['int64', 'float64', 'int32', 'float32']:
                numeric_features.append(feature)
            else:
                print(f"Skipping non-numeric feature: {feature} (dtype: {data[feature].dtype})")
        
        if not numeric_features:
            raise ValueError("No numeric features found for scaling!")
        
        print(f"Using numeric features for scaling: {numeric_features}")
        
        # Scale features
        scaler_name = f"{target_col}_scaler"
        if scaler_name not in self.scalers:
            self.scalers[scaler_name] = StandardScaler()
            scaled_features = self.scalers[scaler_name].fit_transform(data[numeric_features])
        else:
            scaled_features = self.scalers[scaler_name].transform(data[numeric_features])
        
        # Scale target
        target_scaler_name = f"{target_col}_target_scaler"
        if target_scaler_name not in self.scalers:
            self.scalers[target_scaler_name] = StandardScaler()
            scaled_target = self.scalers[target_scaler_name].fit_transform(data[[target_col]])
        else:
            scaled_target = self.scalers[target_scaler_name].transform(data[[target_col]])
        
        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(scaled_features)):
            X.append(scaled_features[i-sequence_length:i])
            y.append(scaled_target[i])
        
        return np.array(X), np.array(y)
    
    def split_data(self, X, y, test_size=0.2, val_size=0.1):
        """Split data into train, validation, and test sets"""
        # First split: train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )
        
        # Second split: train and val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=42, shuffle=False
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    
# Example usage and testing
if __name__ == "__main__":
    processor = EnergyDataProcessor()
    
    # Load all datasets
    smart_home_df = processor.load_smart_home_data()
    homec_df = processor.load_homec_data()
    lighting_df = processor.load_lighting_data()
    
    
    # Get all numeric columns except timestamp and target
    numeric_features = []
    for col in smart_home_df.columns:
        if col not in ['Timestamp', 'Total Power'] and smart_home_df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            numeric_features.append(col)
    
    print(f"Available numeric features: {numeric_features}")
    
    X, y = processor.prepare_sequences(smart_home_df, 'Total Power', 
                                     sequence_length=24, features=numeric_features)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = processor.split_data(X, y)
    
    print(f"\nData shapes:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    print("\nData processing pipeline completed successfully!")
