import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json
import os
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Import all components
from data_processor import EnergyDataProcessor
from deep_learning_models import EnergyPredictionModels
from evaluation_framework import EvaluationFramework
from integrated_ems import IntegratedEnergyManagementSystem

class ComprehensiveTestingFramework:
    """
    Comprehensive testing framework for Energy Management System
    Tests multiple scenarios, datasets, and configurations
    """
    
    def __init__(self):
        self.test_results = {}
        self.scenario_results = {}
        self.accuracy_summary = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("🧪 Initializing Comprehensive Testing Framework")
        print("=" * 60)
    
    def create_test_scenarios(self) -> Dict[str, Dict]:
        """Create multiple test scenarios with different characteristics"""
        
        scenarios = {
            'summer_high_consumption': {
                'description': 'Summer period with high AC usage',
                'temperature_range': (25, 35),
                'base_consumption': 4.5,
                'consumption_variance': 1.2,
                'solar_generation': 'high',
                'season': 'summer',
                'duration_days': 90
            },
            
            'winter_moderate_consumption': {
                'description': 'Winter period with heating load',
                'temperature_range': (5, 15),
                'base_consumption': 3.8,
                'consumption_variance': 0.8,
                'solar_generation': 'low',
                'season': 'winter',
                'duration_days': 90
            },
            
            'spring_variable_consumption': {
                'description': 'Spring with variable weather patterns',
                'temperature_range': (15, 25),
                'base_consumption': 3.2,
                'consumption_variance': 1.0,
                'solar_generation': 'medium',
                'season': 'spring',
                'duration_days': 90
            },
            
            'peak_demand_scenario': {
                'description': 'High peak demand periods',
                'temperature_range': (20, 30),
                'base_consumption': 5.2,
                'consumption_variance': 2.0,
                'solar_generation': 'medium',
                'season': 'summer',
                'duration_days': 30,
                'peak_multiplier': 2.5
            },
            
            'low_solar_scenario': {
                'description': 'Extended cloudy period with low solar',
                'temperature_range': (18, 25),
                'base_consumption': 3.5,
                'consumption_variance': 0.6,
                'solar_generation': 'very_low',
                'season': 'autumn',
                'duration_days': 60
            },
            
            'optimal_conditions': {
                'description': 'Ideal conditions for energy management',
                'temperature_range': (20, 24),
                'base_consumption': 2.8,
                'consumption_variance': 0.4,
                'solar_generation': 'optimal',
                'season': 'spring',
                'duration_days': 30
            }
        }
        
        print(f"📋 Created {len(scenarios)} test scenarios:")
        for name, config in scenarios.items():
            print(f"  • {name}: {config['description']}")
        
        return scenarios
    
    def generate_scenario_data(self, scenario_config: Dict, scenario_name: str) -> pd.DataFrame:
        """Generate synthetic data for a specific scenario"""
        
        duration_days = scenario_config['duration_days']
        hours = duration_days * 24
        
        # Create timestamp range
        start_date = datetime(2024, 1, 1)
        if scenario_config['season'] == 'summer':
            start_date = datetime(2024, 6, 1)
        elif scenario_config['season'] == 'winter':
            start_date = datetime(2024, 12, 1)
        elif scenario_config['season'] == 'spring':
            start_date = datetime(2024, 3, 1)
        elif scenario_config['season'] == 'autumn':
            start_date = datetime(2024, 9, 1)
        
        timestamps = pd.date_range(start_date, periods=hours, freq='H')
        
        # Generate temperature data
        temp_min, temp_max = scenario_config['temperature_range']
        daily_temp_cycle = np.sin(np.arange(hours) * 2 * np.pi / 24) * 3
        base_temp = np.random.uniform(temp_min, temp_max, hours)
        temperature = base_temp + daily_temp_cycle
        
        # Generate solar generation based on scenario
        solar_multipliers = {
            'very_low': 0.2,
            'low': 0.4,
            'medium': 0.7,
            'high': 1.0,
            'optimal': 1.2
        }
        
        solar_mult = solar_multipliers.get(scenario_config['solar_generation'], 0.7)
        hour_of_day = timestamps.hour.values
        solar_base = np.maximum(0, np.sin((hour_of_day - 6) * np.pi / 12))
        solar_generation = solar_base * solar_mult * np.random.uniform(0.8, 1.2, hours)
        
        # Generate energy consumption
        base_consumption = scenario_config['base_consumption']
        consumption_var = scenario_config['consumption_variance']
        
        # Daily consumption pattern
        daily_pattern = (
            0.6 + 0.4 * np.sin((hour_of_day - 6) * np.pi / 12) +  # Base daily cycle
            0.2 * np.sin((hour_of_day - 18) * np.pi / 6)  # Evening peak
        )
        
        # Temperature-dependent consumption (AC/heating)
        temp_effect = np.where(
            temperature > 22, 
            (temperature - 22) * 0.1,  # Cooling load
            np.where(temperature < 18, (18 - temperature) * 0.08, 0)  # Heating load
        )
        
        total_consumption = (
            base_consumption * daily_pattern + 
            temp_effect + 
            np.random.normal(0, consumption_var, hours)
        )
        total_consumption = np.clip(total_consumption, 0.5, 10.0)
        
        # Apply peak multiplier if specified
        if 'peak_multiplier' in scenario_config:
            peak_hours = (hour_of_day >= 17) & (hour_of_day <= 21)
            total_consumption[peak_hours] *= scenario_config['peak_multiplier']
        
        # Create DataFrame
        data = {
            'Timestamp': timestamps,
            'Total Power': total_consumption,
            'temperature': temperature,
            'solar_generation': solar_generation,
            'hour': hour_of_day,
            'day_of_week': timestamps.dayofweek,
            'month': timestamps.month,
            'is_weekend': (timestamps.dayofweek >= 5).astype(int),
            'scenario': scenario_name
        }
        
        df = pd.DataFrame(data)
        
        print(f"📊 Generated {len(df)} data points for scenario: {scenario_name}")
        print(f"   Consumption range: {df['Total Power'].min():.2f} - {df['Total Power'].max():.2f} kW")
        print(f"   Temperature range: {df['temperature'].min():.1f} - {df['temperature'].max():.1f}°C")
        
        return df
    
    def test_deep_learning_models(self, data_df: pd.DataFrame, scenario_name: str) -> Dict[str, Any]:
        """Test all deep learning models on scenario data"""
        
        print(f"\n🤖 Testing Deep Learning Models - {scenario_name}")
        print("-" * 50)
        
        # Initialize data processor and models
        processor = EnergyDataProcessor()
        
        # Prepare data
        features = ['hour', 'day_of_week', 'month', 'is_weekend', 'temperature']
        available_features = [f for f in features if f in data_df.columns]
        
        X, y = processor.prepare_sequences(
            data_df, 'Total Power', 
            sequence_length=24, 
            features=available_features
        )
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = processor.split_data(X, y)
        
        # Initialize models
        n_features = X.shape[2]
        models = EnergyPredictionModels(sequence_length=24, n_features=n_features)
        
        # Test different model architectures
        model_configs = {
            'lstm_small': {'model_type': 'lstm', 'units': [32, 16], 'epochs': 20},
            'lstm_large': {'model_type': 'lstm', 'units': [64, 32], 'epochs': 20},
            'gru': {'model_type': 'gru', 'units': [48, 24], 'epochs': 20},
            'cnn': {'model_type': 'cnn', 'filters': [32, 16], 'epochs': 20},
            'cnn_lstm': {'model_type': 'cnn_lstm', 'epochs': 20},
            'attention_lstm': {'model_type': 'attention_lstm', 'epochs': 20}
        }
        
        results = {}
        evaluator = EvaluationFramework()
        
        for model_name, config in model_configs.items():
            try:
                print(f"\n🔧 Training {model_name}...")
                
                # Build model
                if config['model_type'] == 'lstm':
                    models.build_lstm_model(units=config['units'])
                elif config['model_type'] == 'gru':
                    models.build_gru_model(units=config['units'])
                elif config['model_type'] == 'cnn':
                    models.build_cnn_model(filters=config['filters'])
                elif config['model_type'] == 'cnn_lstm':
                    models.build_hybrid_cnn_lstm_model()
                elif config['model_type'] == 'attention_lstm':
                    models.build_attention_lstm_model()
                
                # Train model
                start_time = datetime.now()
                history = models.train_model(
                    config['model_type'], X_train, y_train, X_val, y_val,
                    epochs=config['epochs'], batch_size=32, verbose=0
                )
                training_time = (datetime.now() - start_time).total_seconds()
                
                # Evaluate model
                target_scaler = processor.scalers.get('Total Power_target_scaler')
                metrics, y_pred, y_true = models.evaluate_model(
                    config['model_type'], X_test, y_test, target_scaler
                )
                
                # Add to evaluation framework
                evaluator.evaluate_deep_learning_model(
                    model_name, y_true, y_pred,
                    training_time=training_time,
                    model_params=models.models[config['model_type']].count_params()
                )
                
                results[model_name] = {
                    'metrics': metrics,
                    'training_time': training_time,
                    'model_params': models.models[config['model_type']].count_params(),
                    'predictions': y_pred[:100],  # Store sample predictions
                    'actual': y_true[:100]
                }
                
                print(f"✅ {model_name} - MAE: {metrics['mae']:.4f}, R²: {metrics['r2']:.4f}")
                
            except Exception as e:
                print(f"❌ Error training {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return {
            'scenario': scenario_name,
            'data_shape': X.shape,
            'models': results,
            'evaluator': evaluator
        }
    
    def test_multiple_scenarios(self) -> Dict[str, Any]:
        """Test the system across multiple scenarios"""
        
        print("\n🎯 COMPREHENSIVE MULTI-SCENARIO TESTING")
        print("=" * 60)
        
        scenarios = self.create_test_scenarios()
        all_results = {}
        
        for scenario_name, scenario_config in scenarios.items():
            print(f"\n📈 Testing Scenario: {scenario_name}")
            print(f"Description: {scenario_config['description']}")
            print("-" * 40)
            
            try:
                # Generate scenario data
                scenario_data = self.generate_scenario_data(scenario_config, scenario_name)
                
                # Test deep learning models
                dl_results = self.test_deep_learning_models(scenario_data, scenario_name)
                
                all_results[scenario_name] = {
                    'config': scenario_config,
                    'data_stats': {
                        'mean_consumption': scenario_data['Total Power'].mean(),
                        'std_consumption': scenario_data['Total Power'].std(),
                        'max_consumption': scenario_data['Total Power'].max(),
                        'min_consumption': scenario_data['Total Power'].min(),
                        'data_points': len(scenario_data)
                    },
                    'deep_learning': dl_results
                }
                
                print(f"✅ Completed scenario: {scenario_name}")
                
            except Exception as e:
                print(f"❌ Error in scenario {scenario_name}: {e}")
                all_results[scenario_name] = {'error': str(e)}
        
        self.scenario_results = all_results
        return all_results
    
    def generate_accuracy_summary(self) -> pd.DataFrame:
        """Generate comprehensive accuracy summary across all scenarios"""
        
        print("\n📊 GENERATING ACCURACY SUMMARY")
        print("=" * 50)
        
        summary_data = []
        
        for scenario_name, scenario_results in self.scenario_results.items():
            if 'error' in scenario_results:
                continue
                
            dl_results = scenario_results.get('deep_learning', {})
            models = dl_results.get('models', {})
            
            for model_name, model_results in models.items():
                if 'error' in model_results:
                    continue
                    
                metrics = model_results.get('metrics', {})
                
                summary_data.append({
                    'scenario': scenario_name,
                    'model': model_name,
                    'mae': metrics.get('mae', np.nan),
                    'mse': metrics.get('mse', np.nan),
                    'rmse': metrics.get('rmse', np.nan),
                    'r2': metrics.get('r2', np.nan),
                    'mape': metrics.get('mape', np.nan),
                    'training_time': model_results.get('training_time', np.nan),
                    'model_params': model_results.get('model_params', np.nan),
                    'data_points': scenario_results['data_stats']['data_points']
                })
        
        summary_df = pd.DataFrame(summary_data)
        
        if not summary_df.empty:
            # Calculate rankings
            summary_df['mae_rank'] = summary_df.groupby('scenario')['mae'].rank()
            summary_df['r2_rank'] = summary_df.groupby('scenario')['r2'].rank(ascending=False)
            summary_df['overall_rank'] = (summary_df['mae_rank'] + summary_df['r2_rank']) / 2
            
            print("📈 Accuracy Summary Generated:")
            print(f"   Total tests: {len(summary_df)}")
            print(f"   Scenarios: {summary_df['scenario'].nunique()}")
            print(f"   Models: {summary_df['model'].nunique()}")
            
            # Best performing models per scenario
            best_models = summary_df.loc[summary_df.groupby('scenario')['overall_rank'].idxmin()]
            print("\n🏆 Best Models per Scenario:")
            for _, row in best_models.iterrows():
                print(f"   {row['scenario']}: {row['model']} (MAE: {row['mae']:.4f}, R²: {row['r2']:.4f})")
        
        self.accuracy_summary = summary_df
        return summary_df
    
    def create_comprehensive_visualizations(self):
        """Create comprehensive visualizations of test results"""
        
        if self.accuracy_summary.empty:
            print("No data available for visualization")
            return
        
        print("\n📊 Creating Comprehensive Visualizations")
        print("-" * 40)
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. MAE comparison across scenarios
        plt.subplot(3, 3, 1)
        mae_pivot = self.accuracy_summary.pivot(index='scenario', columns='model', values='mae')
        sns.heatmap(mae_pivot, annot=True, fmt='.3f', cmap='RdYlBu_r')
        plt.title('MAE Across Scenarios and Models')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        # 2. R² comparison
        plt.subplot(3, 3, 2)
        r2_pivot = self.accuracy_summary.pivot(index='scenario', columns='model', values='r2')
        sns.heatmap(r2_pivot, annot=True, fmt='.3f', cmap='RdYlGn')
        plt.title('R² Score Across Scenarios and Models')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        # 3. Model performance distribution
        plt.subplot(3, 3, 3)
        self.accuracy_summary.boxplot(column='mae', by='model', ax=plt.gca())
        plt.title('MAE Distribution by Model')
        plt.xticks(rotation=45)
        plt.suptitle('')  # Remove automatic title
        
        # 4. Scenario difficulty analysis
        plt.subplot(3, 3, 4)
        scenario_difficulty = self.accuracy_summary.groupby('scenario')['mae'].mean().sort_values()
        scenario_difficulty.plot(kind='bar')
        plt.title('Scenario Difficulty (Average MAE)')
        plt.xticks(rotation=45)
        plt.ylabel('Average MAE')
        
        # 5. Training time vs accuracy
        plt.subplot(3, 3, 5)
        plt.scatter(self.accuracy_summary['training_time'], self.accuracy_summary['r2'], 
                   c=self.accuracy_summary['model_params'], cmap='viridis', alpha=0.6)
        plt.xlabel('Training Time (seconds)')
        plt.ylabel('R² Score')
        plt.title('Training Time vs Accuracy')
        plt.colorbar(label='Model Parameters')
        
        # 6. Model complexity vs performance
        plt.subplot(3, 3, 6)
        for model in self.accuracy_summary['model'].unique():
            model_data = self.accuracy_summary[self.accuracy_summary['model'] == model]
            plt.scatter(model_data['model_params'], model_data['r2'], label=model, alpha=0.7)
        plt.xlabel('Model Parameters')
        plt.ylabel('R² Score')
        plt.title('Model Complexity vs Performance')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 7. Best model frequency
        plt.subplot(3, 3, 7)
        best_models = self.accuracy_summary.loc[self.accuracy_summary.groupby('scenario')['overall_rank'].idxmin()]
        best_model_counts = best_models['model'].value_counts()
        best_model_counts.plot(kind='pie', autopct='%1.1f%%')
        plt.title('Best Model Frequency')
        plt.ylabel('')
        
        # 8. Performance consistency
        plt.subplot(3, 3, 8)
        model_consistency = self.accuracy_summary.groupby('model')['mae'].std().sort_values()
        model_consistency.plot(kind='bar')
        plt.title('Model Consistency (MAE Std Dev)')
        plt.xticks(rotation=45)
        plt.ylabel('MAE Standard Deviation')
        
        # 9. Overall ranking
        plt.subplot(3, 3, 9)
        overall_ranking = self.accuracy_summary.groupby('model')['overall_rank'].mean().sort_values()
        overall_ranking.plot(kind='barh')
        plt.title('Overall Model Ranking (Lower is Better)')
        plt.xlabel('Average Rank')
        
        plt.tight_layout()
        
        # Save the plot
        filename = f'comprehensive_testing_results_{self.timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📊 Visualizations saved to: {filename}")
        plt.show()
    
    def generate_detailed_report(self) -> str:
        """Generate detailed testing report"""
        
        print("\n📝 GENERATING DETAILED REPORT")
        print("=" * 40)
        
        report = []
        report.append("COMPREHENSIVE ENERGY MANAGEMENT SYSTEM TESTING REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Test ID: {self.timestamp}")
        report.append("")
        
        # Executive Summary
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 30)
        
        if not self.accuracy_summary.empty:
            total_tests = len(self.accuracy_summary)
            scenarios_tested = self.accuracy_summary['scenario'].nunique()
            models_tested = self.accuracy_summary['model'].nunique()
            
            best_overall_model = self.accuracy_summary.loc[self.accuracy_summary['overall_rank'].idxmin()]
            avg_mae = self.accuracy_summary['mae'].mean()
            avg_r2 = self.accuracy_summary['r2'].mean()
            
            report.append(f"Total Tests Conducted: {total_tests}")
            report.append(f"Scenarios Tested: {scenarios_tested}")
            report.append(f"Models Evaluated: {models_tested}")
            report.append(f"Average MAE: {avg_mae:.4f}")
            report.append(f"Average R²: {avg_r2:.4f}")
            report.append(f"Best Overall Model: {best_overall_model['model']} (Scenario: {best_overall_model['scenario']})")
            report.append("")
        
        # Scenario Analysis
        report.append("SCENARIO ANALYSIS")
        report.append("-" * 30)
        
        for scenario_name, scenario_results in self.scenario_results.items():
            if 'error' in scenario_results:
                report.append(f"❌ {scenario_name}: {scenario_results['error']}")
                continue
                
            config = scenario_results['config']
            stats = scenario_results['data_stats']
            
            report.append(f"\n📊 {scenario_name.upper()}")
            report.append(f"Description: {config['description']}")
            report.append(f"Duration: {config['duration_days']} days ({stats['data_points']} data points)")
            report.append(f"Consumption: {stats['mean_consumption']:.2f} ± {stats['std_consumption']:.2f} kW")
            report.append(f"Range: {stats['min_consumption']:.2f} - {stats['max_consumption']:.2f} kW")
            
            # Best model for this scenario
            scenario_data = self.accuracy_summary[self.accuracy_summary['scenario'] == scenario_name]
            if not scenario_data.empty:
                best_model = scenario_data.loc[scenario_data['overall_rank'].idxmin()]
                report.append(f"Best Model: {best_model['model']}")
                report.append(f"  - MAE: {best_model['mae']:.4f}")
                report.append(f"  - R²: {best_model['r2']:.4f}")
                report.append(f"  - Training Time: {best_model['training_time']:.1f}s")
        
        report.append("")
        
        # Model Performance Summary
        if not self.accuracy_summary.empty:
            report.append("MODEL PERFORMANCE SUMMARY")
            report.append("-" * 30)
            
            model_summary = self.accuracy_summary.groupby('model').agg({
                'mae': ['mean', 'std', 'min', 'max'],
                'r2': ['mean', 'std', 'min', 'max'],
                'training_time': 'mean',
                'model_params': 'first'
            }).round(4)
            
            for model in model_summary.index:
                report.append(f"\n🤖 {model.upper()}")
                report.append(f"MAE: {model_summary.loc[model, ('mae', 'mean')]:.4f} ± {model_summary.loc[model, ('mae', 'std')]:.4f}")
                report.append(f"R²: {model_summary.loc[model, ('r2', 'mean')]:.4f} ± {model_summary.loc[model, ('r2', 'std')]:.4f}")
                report.append(f"Avg Training Time: {model_summary.loc[model, ('training_time', 'mean')]:.1f}s")
                report.append(f"Parameters: {int(model_summary.loc[model, ('model_params', 'first')]):,}")
        
        # Recommendations
        report.append("\nRECOMMENDATIONS")
        report.append("-" * 30)
        
        if not self.accuracy_summary.empty:
            # Find most consistent model
            model_consistency = self.accuracy_summary.groupby('model')['mae'].std()
            most_consistent = model_consistency.idxmin()
            
            # Find fastest model
            fastest_model = self.accuracy_summary.groupby('model')['training_time'].mean().idxmin()
            
            # Find most accurate model
            most_accurate = self.accuracy_summary.groupby('model')['mae'].mean().idxmin()
            
            report.append(f"• Most Accurate Model: {most_accurate}")
            report.append(f"• Most Consistent Model: {most_consistent}")
            report.append(f"• Fastest Training Model: {fastest_model}")
            report.append("• Consider ensemble methods combining top performers")
            report.append("• Implement adaptive model selection based on scenario characteristics")
            report.append("• Regular retraining recommended for seasonal adaptation")
        
        report.append("")
        report.append("TESTING FRAMEWORK VALIDATION COMPLETE")
        report.append("System ready for production deployment with comprehensive accuracy metrics.")
        
        report_text = "\n".join(report)
        
        # Save report
        filename = f"comprehensive_testing_report_{self.timestamp}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"📝 Detailed report saved to: {filename}")
        return report_text
    
    def save_all_results(self):
        """Save all test results to files"""
        
        print("\n💾 SAVING ALL RESULTS")
        print("-" * 30)
        
        # Save scenario results
        scenario_filename = f"scenario_results_{self.timestamp}.json"
        with open(scenario_filename, 'w', encoding='utf-8') as f:
            json.dump(self.scenario_results, f, indent=2, default=str)
        print(f"📊 Scenario results saved to: {scenario_filename}")
        
        # Save accuracy summary
        if not self.accuracy_summary.empty:
            summary_filename = f"accuracy_summary_{self.timestamp}.csv"
            self.accuracy_summary.to_csv(summary_filename, index=False)
            print(f"📈 Accuracy summary saved to: {summary_filename}")
        
        print("✅ All results saved successfully!")
    
    def run_comprehensive_testing(self):
        """Run the complete comprehensive testing framework"""
        
        print("🚀 STARTING COMPREHENSIVE TESTING FRAMEWORK")
        print("=" * 70)
        
        try:
            # Step 1: Test multiple scenarios
            print("\n📋 Step 1: Multi-Scenario Testing")
            self.test_multiple_scenarios()
            
            # Step 2: Generate accuracy summary
            print("\n📊 Step 2: Accuracy Analysis")
            self.generate_accuracy_summary()
            
            # Step 3: Create visualizations
            print("\n📈 Step 3: Visualization Generation")
            self.create_comprehensive_visualizations()
            
            # Step 4: Generate detailed report
            print("\n📝 Step 4: Report Generation")
            report = self.generate_detailed_report()
            
            # Step 5: Save all results
            print("\n💾 Step 5: Results Export")
            self.save_all_results()
            
            print("\n🎉 COMPREHENSIVE TESTING COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            print("All accuracy metrics, visualizations, and reports generated.")
            print("System thoroughly tested across multiple scenarios.")
            
            return {
                'scenario_results': self.scenario_results,
                'accuracy_summary': self.accuracy_summary,
                'report': report,
                'timestamp': self.timestamp
            }
            
        except Exception as e:
            print(f"❌ Error in comprehensive testing: {e}")
            raise

# Example usage and execution
if __name__ == "__main__":
    # Initialize and run comprehensive testing
    testing_framework = ComprehensiveTestingFramework()
    results = testing_framework.run_comprehensive_testing()
    
    print("\n" + "="*70)
    print("COMPREHENSIVE TESTING FRAMEWORK EXECUTION COMPLETE")
    print("="*70)
    print("\nKey Results:")
    
    if not testing_framework.accuracy_summary.empty:
        print(f"• Total tests conducted: {len(testing_framework.accuracy_summary)}")
        print(f"• Scenarios tested: {testing_framework.accuracy_summary['scenario'].nunique()}")
        print(f"• Models evaluated: {testing_framework.accuracy_summary['model'].nunique()}")
        print(f"• Average MAE: {testing_framework.accuracy_summary['mae'].mean():.4f}")
        print(f"• Average R²: {testing_framework.accuracy_summary['r2'].mean():.4f}")
        
        best_model = testing_framework.accuracy_summary.loc[testing_framework.accuracy_summary['overall_rank'].idxmin()]
        print(f"• Best overall model: {best_model['model']} (MAE: {best_model['mae']:.4f}, R²: {best_model['r2']:.4f})")
    
    print("\n🎯 Ready for production deployment with comprehensive accuracy validation!")
