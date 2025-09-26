import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, GRU, Dense, Dropout, Conv1D, MaxPooling1D, 
    Flatten, Input, BatchNormalization, Attention
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class EnergyPredictionModels:
    """
    Deep Learning models for energy consumption prediction
    Includes LSTM, GRU, CNN, and hybrid architectures
    """
    
    def __init__(self, sequence_length=24, n_features=9):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.models = {}
        self.histories = {}
        
    def build_lstm_model(self, units=[64, 32], dropout_rate=0.2):
        """Build LSTM model for time series prediction"""
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            LSTM(units[0], return_sequences=True, dropout=dropout_rate),
            BatchNormalization(),
            LSTM(units[1], dropout=dropout_rate),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dropout(dropout_rate),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.models['lstm'] = model
        print("LSTM model built successfully")
        return model
    
    def build_gru_model(self, units=[64, 32], dropout_rate=0.2):
        """Build GRU model for time series prediction"""
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            GRU(units[0], return_sequences=True, dropout=dropout_rate),
            BatchNormalization(),
            GRU(units[1], dropout=dropout_rate),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dropout(dropout_rate),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.models['gru'] = model
        print("GRU model built successfully")
        return model
    
    def build_cnn_model(self, filters=[64, 32], kernel_size=3, dropout_rate=0.2):
        """Build CNN model for pattern recognition in time series"""
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            Conv1D(filters[0], kernel_size, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Conv1D(filters[1], kernel_size, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dropout(dropout_rate),
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.models['cnn'] = model
        print("CNN model built successfully")
        return model
    
    def build_hybrid_cnn_lstm_model(self, cnn_filters=64, lstm_units=32, dropout_rate=0.2):
        """Build hybrid CNN-LSTM model combining pattern recognition and sequence modeling"""
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            Conv1D(cnn_filters, 3, activation='relu', padding='same'),
            BatchNormalization(),
            Conv1D(cnn_filters//2, 3, activation='relu', padding='same'),
            BatchNormalization(),
            LSTM(lstm_units, dropout=dropout_rate),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dropout(dropout_rate),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.models['cnn_lstm'] = model
        print("Hybrid CNN-LSTM model built successfully")
        return model
    
    def build_attention_lstm_model(self, lstm_units=64, dropout_rate=0.2):
        """Build LSTM model with attention mechanism"""
        # Input layer
        inputs = Input(shape=(self.sequence_length, self.n_features))
        
        # LSTM layers
        lstm_out = LSTM(lstm_units, return_sequences=True, dropout=dropout_rate)(inputs)
        lstm_out = BatchNormalization()(lstm_out)
        
        # Attention mechanism (fixed to use Keras operations)
        from tensorflow.keras import ops
        
        attention_weights = Dense(1, activation='tanh')(lstm_out)
        attention_weights = ops.softmax(attention_weights, axis=1)
        context_vector = ops.sum(lstm_out * attention_weights, axis=1)
        
        # Dense layers
        dense_out = Dense(32, activation='relu')(context_vector)
        dense_out = Dropout(dropout_rate)(dense_out)
        dense_out = Dense(16, activation='relu')(dense_out)
        outputs = Dense(1, activation='linear')(dense_out)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.models['attention_lstm'] = model
        print("Attention LSTM model built successfully")
        return model
    
    def train_model(self, model_name, X_train, y_train, X_val, y_val, 
                   epochs=100, batch_size=32, verbose=1):
        """Train a specific model"""
        if model_name not in self.models:
            print(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
            return None
        
        model = self.models[model_name]
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )
        
        print(f"Training {model_name} model...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose
        )
        
        self.histories[model_name] = history
        print(f"{model_name} model training completed")
        return history
    
    def evaluate_model(self, model_name, X_test, y_test, scaler=None):
        """Evaluate model performance"""
        if model_name not in self.models:
            print(f"Model {model_name} not found")
            return None
        
        model = self.models[model_name]
        
        # Make predictions
        y_pred = model.predict(X_test, verbose=0)
        
        # Inverse transform if scaler provided
        if scaler is not None:
            y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_orig = scaler.inverse_transform(y_pred).flatten()
        else:
            y_test_orig = y_test.flatten()
            y_pred_orig = y_pred.flatten()
        
        # Calculate metrics
        mae = mean_absolute_error(y_test_orig, y_pred_orig)
        mse = mean_squared_error(y_test_orig, y_pred_orig)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_orig, y_pred_orig)
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"\n{model_name} Model Evaluation:")
        print(f"MAE: {mae:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²: {r2:.4f}")
        
        return metrics, y_pred_orig, y_test_orig
    
    def plot_training_history(self, model_name):
        """Plot training history"""
        if model_name not in self.histories:
            print(f"No training history found for {model_name}")
            return
        
        history = self.histories[model_name]
        
        plt.figure(figsize=(12, 4))
        
        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title(f'{model_name} - Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # MAE plot
        plt.subplot(1, 2, 2)
        plt.plot(history.history['mae'], label='Training MAE')
        plt.plot(history.history['val_mae'], label='Validation MAE')
        plt.title(f'{model_name} - Training MAE')
        plt.xlabel('Epoch')
        plt.ylabel('MAE')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_predictions(self, model_name, y_true, y_pred, n_samples=200):
        """Plot predictions vs actual values"""
        plt.figure(figsize=(15, 5))
        
        # Time series plot
        plt.subplot(1, 2, 1)
        plt.plot(y_true[:n_samples], label='Actual', alpha=0.7)
        plt.plot(y_pred[:n_samples], label='Predicted', alpha=0.7)
        plt.title(f'{model_name} - Predictions vs Actual')
        plt.xlabel('Time Steps')
        plt.ylabel('Energy Consumption')
        plt.legend()
        
        # Scatter plot
        plt.subplot(1, 2, 2)
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(f'{model_name} - Actual vs Predicted')
        
        plt.tight_layout()
        plt.show()
    
    def compare_models(self, X_test, y_test, scaler=None):
        """Compare performance of all trained models"""
        results = {}
        
        for model_name in self.models.keys():
            metrics, y_pred, y_true = self.evaluate_model(model_name, X_test, y_test, scaler)
            results[model_name] = metrics
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(results).T
        comparison_df = comparison_df.round(4)
        
        print("\nModel Comparison:")
        print(comparison_df)
        
        # Plot comparison
        plt.figure(figsize=(12, 8))
        
        metrics_to_plot = ['mae', 'mse', 'rmse', 'r2']
        for i, metric in enumerate(metrics_to_plot):
            plt.subplot(2, 2, i+1)
            values = comparison_df[metric].values
            models = comparison_df.index
            plt.bar(models, values)
            plt.title(f'{metric.upper()} Comparison')
            plt.xticks(rotation=45)
            
            # Highlight best model
            if metric == 'r2':
                best_idx = np.argmax(values)
            else:
                best_idx = np.argmin(values)
            plt.bar(models[best_idx], values[best_idx], color='red', alpha=0.7)
        
        plt.tight_layout()
        plt.show()
        
        return comparison_df
    
    def save_models(self, filepath_prefix='energy_model'):
        """Save all trained models"""
        for model_name, model in self.models.items():
            filepath = f"{filepath_prefix}_{model_name}.h5"
            model.save(filepath)
            print(f"Saved {model_name} model to {filepath}")
    
    def load_model(self, model_name, filepath):
        """Load a saved model"""
        try:
            model = tf.keras.models.load_model(filepath)
            self.models[model_name] = model
            print(f"Loaded {model_name} model from {filepath}")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

# Example usage and testing
if __name__ == "__main__":
    # Import data processor
    from data_processor import EnergyDataProcessor
    
    # Initialize processor and load data
    processor = EnergyDataProcessor()
    smart_home_df = processor.load_smart_home_data()
    
    # Get all available features first
    all_features = [col for col in smart_home_df.columns 
                   if col not in ['Total Power', 'Timestamp', 'Date', 'Time']]
    
    print(f"All available features: {all_features}")
    
    # Filter to only numeric features (same logic as data processor)
    numeric_features = []
    for feature in all_features:
        if smart_home_df[feature].dtype in ['int64', 'float64', 'int32', 'float32']:
            numeric_features.append(feature)
        else:
            print(f"Skipping non-numeric feature: {feature} (dtype: {smart_home_df[feature].dtype})")
    
    print(f"Numeric features for modeling: {numeric_features}")
    
    # Prepare data with only numeric features
    X, y = processor.prepare_sequences(smart_home_df, 'Total Power', 
                                     sequence_length=24, features=numeric_features)
    
    print(f"Data shapes - X: {X.shape}, y: {y.shape}")
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = processor.split_data(X, y)
    
    n_features = X.shape[2]  # Get from actual data shape instead of counting features
    models = EnergyPredictionModels(sequence_length=24, n_features=n_features)
    
    print(f"Initializing models with {n_features} features (from data shape: {X.shape})")
    
    # Build all models
    models.build_lstm_model()
    models.build_gru_model()
    models.build_cnn_model()
    models.build_hybrid_cnn_lstm_model()
    models.build_attention_lstm_model()
    
    # Train models (reduced epochs for demo)
    for model_name in ['lstm', 'gru', 'cnn', 'cnn_lstm', 'attention_lstm']:
        print(f"\n{'='*50}")
        print(f"Training {model_name.upper()} Model")
        print(f"{'='*50}")
        
        models.train_model(
            model_name, X_train, y_train, X_val, y_val,
            epochs=50, batch_size=32, verbose=1
        )
        
        # Plot training history
        models.plot_training_history(model_name)
    
    # Compare all models
    target_scaler = processor.scalers.get('Total Power_target_scaler')
    comparison_results = models.compare_models(X_test, y_test, target_scaler)
    
    # Plot predictions for best model
    best_model = comparison_results['r2'].idxmax()
    print(f"\nBest performing model: {best_model}")
    
    metrics, y_pred, y_true = models.evaluate_model(best_model, X_test, y_test, target_scaler)
    models.plot_predictions(best_model, y_true, y_pred)
    
    # Save models
    models.save_models('energy_prediction_model')
    
    print("\nDeep learning models training and evaluation completed!")
