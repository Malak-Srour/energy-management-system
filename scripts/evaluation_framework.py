import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class EvaluationFramework:
    """
    Comprehensive evaluation framework for Energy Management System
    Evaluates both Deep Learning and Reinforcement Learning models
    """
    
    def __init__(self):
        self.results = {
            'deep_learning': {},
            'reinforcement_learning': {},
            'comparison': {}
        }
        self.evaluation_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def evaluate_deep_learning_model(self, model_name: str, y_true: np.ndarray, 
                                   y_pred: np.ndarray, training_time: float = None,
                                   model_params: int = None) -> Dict[str, float]:
        """
        Evaluate deep learning model performance
        
        Args:
            model_name: Name of the model (e.g., 'lstm', 'gru', 'cnn')
            y_true: True values
            y_pred: Predicted values
            training_time: Training time in seconds
            model_params: Number of model parameters
        
        Returns:
            Dictionary containing evaluation metrics
        """
        
        # Flatten arrays if needed
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Calculate standard regression metrics
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Calculate additional metrics
        mape = self._calculate_mape(y_true, y_pred)
        smape = self._calculate_smape(y_true, y_pred)
        
        # Statistical tests
        residuals = y_true - y_pred
        normality_p_value = stats.shapiro(residuals[:5000] if len(residuals) > 5000 else residuals)[1]
        
        # Prediction intervals
        prediction_std = np.std(residuals)
        
        # Energy-specific metrics
        energy_efficiency_score = self._calculate_energy_efficiency_score(y_true, y_pred)
        peak_prediction_accuracy = self._calculate_peak_prediction_accuracy(y_true, y_pred)
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'smape': smape,
            'prediction_std': prediction_std,
            'normality_p_value': normality_p_value,
            'energy_efficiency_score': energy_efficiency_score,
            'peak_prediction_accuracy': peak_prediction_accuracy,
            'training_time': training_time,
            'model_parameters': model_params
        }
        
        self.results['deep_learning'][model_name] = metrics
        
        print(f"\n{model_name.upper()} Model Evaluation Results:")
        print(f"{'='*50}")
        print(f"MAE: {mae:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²: {r2:.4f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"SMAPE: {smape:.2f}%")
        print(f"Energy Efficiency Score: {energy_efficiency_score:.4f}")
        print(f"Peak Prediction Accuracy: {peak_prediction_accuracy:.4f}")
        
        return metrics
    
    def evaluate_rl_agent(self, agent_name: str, training_history: Dict, 
                         evaluation_results: List[Dict], training_time: float = None) -> Dict[str, float]:
        """
        Evaluate reinforcement learning agent performance
        
        Args:
            agent_name: Name of the agent (e.g., 'dqn', 'ppo')
            training_history: Training history from RL trainer
            evaluation_results: Evaluation results from RL trainer
            training_time: Training time in seconds
        
        Returns:
            Dictionary containing evaluation metrics
        """
        
        # Extract training metrics
        final_rewards = training_history['rewards'][-100:]  # Last 100 episodes
        cumulative_reward = np.sum(final_rewards)
        average_reward = np.mean(final_rewards)
        reward_std = np.std(final_rewards)
        
        # Learning stability
        reward_trend = self._calculate_trend(training_history['rewards'])
        convergence_episode = self._find_convergence_point(training_history['rewards'])
        
        # Evaluation metrics
        eval_rewards = [r['total_reward'] for r in evaluation_results]
        eval_energy = [r['energy_consumed'] for r in evaluation_results]
        eval_violations = [r['comfort_violations'] for r in evaluation_results]
        
        avg_eval_reward = np.mean(eval_rewards)
        avg_energy_consumed = np.mean(eval_energy)
        avg_comfort_violations = np.mean(eval_violations)
        
        # Energy savings calculation (compared to baseline)
        baseline_consumption = 4.0  # Assumed baseline consumption
        energy_savings_percentage = ((baseline_consumption - avg_energy_consumed) / baseline_consumption) * 100
        
        # Consistency metrics
        reward_consistency = 1 / (1 + np.std(eval_rewards))  # Higher is better
        energy_consistency = 1 / (1 + np.std(eval_energy))
        
        # Policy efficiency
        if 'avg_solar_usage' in evaluation_results[0]:
            avg_solar_usage = np.mean([r['avg_solar_usage'] for r in evaluation_results])
            solar_utilization_rate = avg_solar_usage / max(avg_energy_consumed, 0.001)
        else:
            avg_solar_usage = 0
            solar_utilization_rate = 0
        
        metrics = {
            'cumulative_reward': cumulative_reward,
            'average_reward': average_reward,
            'reward_std': reward_std,
            'reward_trend': reward_trend,
            'convergence_episode': convergence_episode,
            'avg_eval_reward': avg_eval_reward,
            'avg_energy_consumed': avg_energy_consumed,
            'avg_comfort_violations': avg_comfort_violations,
            'energy_savings_percentage': energy_savings_percentage,
            'reward_consistency': reward_consistency,
            'energy_consistency': energy_consistency,
            'solar_utilization_rate': solar_utilization_rate,
            'training_time': training_time
        }
        
        self.results['reinforcement_learning'][agent_name] = metrics
        
        print(f"\n{agent_name.upper()} Agent Evaluation Results:")
        print(f"{'='*50}")
        print(f"Average Reward: {average_reward:.2f}")
        print(f"Cumulative Reward: {cumulative_reward:.2f}")
        print(f"Energy Consumed: {avg_energy_consumed:.2f} kW")
        print(f"Energy Savings: {energy_savings_percentage:.1f}%")
        print(f"Comfort Violations: {avg_comfort_violations:.1f}")
        print(f"Solar Utilization: {solar_utilization_rate:.2f}")
        print(f"Convergence Episode: {convergence_episode}")
        
        return metrics
    
    def compare_deep_learning_models(self) -> pd.DataFrame:
        """Compare all deep learning models"""
        if not self.results['deep_learning']:
            print("No deep learning models to compare")
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(self.results['deep_learning']).T
        comparison_df = comparison_df.round(4)
        
        # Rank models
        ranking_metrics = ['mae', 'mse', 'rmse']  # Lower is better
        for metric in ranking_metrics:
            if metric in comparison_df.columns:
                comparison_df[f'{metric}_rank'] = comparison_df[metric].rank()
        
        # R² ranking (higher is better)
        if 'r2' in comparison_df.columns:
            comparison_df['r2_rank'] = comparison_df['r2'].rank(ascending=False)
        
        # Overall ranking
        rank_cols = [col for col in comparison_df.columns if col.endswith('_rank')]
        if rank_cols:
            comparison_df['overall_rank'] = comparison_df[rank_cols].mean(axis=1)
            comparison_df = comparison_df.sort_values('overall_rank')
        
        self.results['comparison']['deep_learning'] = comparison_df.to_dict()
        
        print("\nDeep Learning Models Comparison:")
        print("="*60)
        print(comparison_df[['mae', 'mse', 'r2', 'energy_efficiency_score']].to_string())
        
        return comparison_df
    
    def compare_rl_agents(self) -> pd.DataFrame:
        """Compare all RL agents"""
        if not self.results['reinforcement_learning']:
            print("No RL agents to compare")
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(self.results['reinforcement_learning']).T
        comparison_df = comparison_df.round(4)
        
        # Rank agents (higher reward is better, lower energy consumption is better)
        if 'average_reward' in comparison_df.columns:
            comparison_df['reward_rank'] = comparison_df['average_reward'].rank(ascending=False)
        
        if 'avg_energy_consumed' in comparison_df.columns:
            comparison_df['energy_rank'] = comparison_df['avg_energy_consumed'].rank()
        
        if 'energy_savings_percentage' in comparison_df.columns:
            comparison_df['savings_rank'] = comparison_df['energy_savings_percentage'].rank(ascending=False)
        
        # Overall ranking
        rank_cols = [col for col in comparison_df.columns if col.endswith('_rank')]
        if rank_cols:
            comparison_df['overall_rank'] = comparison_df[rank_cols].mean(axis=1)
            comparison_df = comparison_df.sort_values('overall_rank')
        
        self.results['comparison']['reinforcement_learning'] = comparison_df.to_dict()
        
        print("\nReinforcement Learning Agents Comparison:")
        print("="*60)
        print(comparison_df[['average_reward', 'avg_energy_consumed', 'energy_savings_percentage', 'solar_utilization_rate']].to_string())
        
        return comparison_df
    
    def cross_paradigm_comparison(self) -> Dict[str, Any]:
        """Compare deep learning vs reinforcement learning approaches"""
        if not self.results['deep_learning'] or not self.results['reinforcement_learning']:
            print("Need both DL and RL results for cross-paradigm comparison")
            return {}
        
        # Get best models from each paradigm
        dl_comparison = self.compare_deep_learning_models()
        rl_comparison = self.compare_rl_agents()
        
        if dl_comparison.empty or rl_comparison.empty:
            return {}
        
        best_dl_model = dl_comparison.index[0]
        best_rl_agent = rl_comparison.index[0]
        
        best_dl_metrics = self.results['deep_learning'][best_dl_model]
        best_rl_metrics = self.results['reinforcement_learning'][best_rl_agent]
        
        comparison = {
            'best_deep_learning': {
                'model': best_dl_model,
                'r2_score': best_dl_metrics.get('r2', 0),
                'mae': best_dl_metrics.get('mae', float('inf')),
                'energy_efficiency_score': best_dl_metrics.get('energy_efficiency_score', 0),
                'training_time': best_dl_metrics.get('training_time', 0)
            },
            'best_reinforcement_learning': {
                'agent': best_rl_agent,
                'average_reward': best_rl_metrics.get('average_reward', 0),
                'energy_savings_percentage': best_rl_metrics.get('energy_savings_percentage', 0),
                'solar_utilization_rate': best_rl_metrics.get('solar_utilization_rate', 0),
                'training_time': best_rl_metrics.get('training_time', 0)
            },
            'paradigm_strengths': {
                'deep_learning': [
                    "Excellent for pattern recognition in historical data",
                    "High accuracy in energy consumption prediction",
                    "Fast inference time for real-time predictions",
                    "Well-established evaluation metrics"
                ],
                'reinforcement_learning': [
                    "Adaptive decision-making in dynamic environments",
                    "Direct optimization of energy savings",
                    "Handles multi-objective optimization naturally",
                    "Learns optimal control policies through interaction"
                ]
            }
        }
        
        self.results['comparison']['cross_paradigm'] = comparison
        
        print("\nCross-Paradigm Comparison:")
        print("="*60)
        print(f"Best Deep Learning Model: {best_dl_model}")
        print(f"  - R² Score: {best_dl_metrics.get('r2', 0):.4f}")
        print(f"  - MAE: {best_dl_metrics.get('mae', 0):.4f}")
        print(f"  - Energy Efficiency Score: {best_dl_metrics.get('energy_efficiency_score', 0):.4f}")
        
        print(f"\nBest RL Agent: {best_rl_agent}")
        print(f"  - Average Reward: {best_rl_metrics.get('average_reward', 0):.2f}")
        print(f"  - Energy Savings: {best_rl_metrics.get('energy_savings_percentage', 0):.1f}%")
        print(f"  - Solar Utilization: {best_rl_metrics.get('solar_utilization_rate', 0):.2f}")
        
        return comparison
    
    def generate_comprehensive_report(self) -> str:
        """Generate comprehensive evaluation report"""
        report = []
        report.append("ENERGY MANAGEMENT SYSTEM - EVALUATION REPORT")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Deep Learning Results
        if self.results['deep_learning']:
            report.append("DEEP LEARNING MODELS EVALUATION")
            report.append("-" * 40)
            dl_df = self.compare_deep_learning_models()
            report.append(dl_df.to_string())
            report.append("")
        
        # Reinforcement Learning Results
        if self.results['reinforcement_learning']:
            report.append("REINFORCEMENT LEARNING AGENTS EVALUATION")
            report.append("-" * 40)
            rl_df = self.compare_rl_agents()
            report.append(rl_df.to_string())
            report.append("")
        
        # Cross-paradigm comparison
        cross_comparison = self.cross_paradigm_comparison()
        if cross_comparison:
            report.append("CROSS-PARADIGM COMPARISON")
            report.append("-" * 40)
            report.append(f"Best DL Model: {cross_comparison['best_deep_learning']['model']}")
            report.append(f"Best RL Agent: {cross_comparison['best_reinforcement_learning']['agent']}")
            report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 40)
        recommendations = self._generate_recommendations()
        for rec in recommendations:
            report.append(f"• {rec}")
        
        report_text = "\n".join(report)
        
        # Save report
        filename = f"energy_management_evaluation_report_{self.evaluation_timestamp}.txt"
        with open(filename, 'w') as f:
            f.write(report_text)
        
        print(f"\nComprehensive report saved to: {filename}")
        return report_text
    
    def visualize_results(self):
        """Create comprehensive visualizations"""
        fig = plt.figure(figsize=(20, 15))
        
        # Deep Learning Models Comparison
        if self.results['deep_learning']:
            plt.subplot(3, 3, 1)
            dl_data = self.results['deep_learning']
            models = list(dl_data.keys())
            mae_values = [dl_data[model]['mae'] for model in models]
            plt.bar(models, mae_values)
            plt.title('Deep Learning Models - MAE Comparison')
            plt.xticks(rotation=45)
            plt.ylabel('MAE')
            
            plt.subplot(3, 3, 2)
            r2_values = [dl_data[model]['r2'] for model in models]
            plt.bar(models, r2_values)
            plt.title('Deep Learning Models - R² Comparison')
            plt.xticks(rotation=45)
            plt.ylabel('R² Score')
            
            plt.subplot(3, 3, 3)
            efficiency_values = [dl_data[model]['energy_efficiency_score'] for model in models]
            plt.bar(models, efficiency_values)
            plt.title('Deep Learning Models - Energy Efficiency')
            plt.xticks(rotation=45)
            plt.ylabel('Efficiency Score')
        
        # Reinforcement Learning Agents Comparison
        if self.results['reinforcement_learning']:
            plt.subplot(3, 3, 4)
            rl_data = self.results['reinforcement_learning']
            agents = list(rl_data.keys())
            reward_values = [rl_data[agent]['average_reward'] for agent in agents]
            plt.bar(agents, reward_values)
            plt.title('RL Agents - Average Reward')
            plt.xticks(rotation=45)
            plt.ylabel('Average Reward')
            
            plt.subplot(3, 3, 5)
            energy_values = [rl_data[agent]['avg_energy_consumed'] for agent in agents]
            plt.bar(agents, energy_values)
            plt.title('RL Agents - Energy Consumption')
            plt.xticks(rotation=45)
            plt.ylabel('Energy (kW)')
            
            plt.subplot(3, 3, 6)
            savings_values = [rl_data[agent]['energy_savings_percentage'] for agent in agents]
            plt.bar(agents, savings_values)
            plt.title('RL Agents - Energy Savings')
            plt.xticks(rotation=45)
            plt.ylabel('Savings (%)')
        
        # Cross-paradigm radar chart
        if self.results['deep_learning'] and self.results['reinforcement_learning']:
            plt.subplot(3, 3, 7)
            self._create_radar_chart()
        
        # Performance vs Complexity
        plt.subplot(3, 3, 8)
        self._plot_performance_complexity()
        
        # Training time comparison
        plt.subplot(3, 3, 9)
        self._plot_training_times()
        
        plt.tight_layout()
        plt.savefig(f'evaluation_results_{self.evaluation_timestamp}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, filename: str = None):
        """Save evaluation results to JSON file"""
        if filename is None:
            filename = f"evaluation_results_{self.evaluation_timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"Results saved to: {filename}")
    
    # Helper methods
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error"""
        return np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error"""
        return np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100
    
    def _calculate_energy_efficiency_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate energy efficiency score based on prediction accuracy"""
        mae = mean_absolute_error(y_true, y_pred)
        max_consumption = np.max(y_true)
        return max(0, 1 - (mae / max_consumption))
    
    def _calculate_peak_prediction_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate accuracy in predicting peak consumption periods"""
        threshold = np.percentile(y_true, 90)  # Top 10% as peaks
        peak_indices = y_true >= threshold
        
        if np.sum(peak_indices) == 0:
            return 0.0
        
        peak_mae = mean_absolute_error(y_true[peak_indices], y_pred[peak_indices])
        peak_max = np.max(y_true[peak_indices])
        return max(0, 1 - (peak_mae / peak_max))
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate trend in values (positive = improving)"""
        if len(values) < 2:
            return 0
        x = np.arange(len(values))
        slope, _, _, _, _ = stats.linregress(x, values)
        return slope
    
    def _find_convergence_point(self, rewards: List[float], window: int = 50) -> int:
        """Find episode where training converged"""
        if len(rewards) < window * 2:
            return len(rewards)
        
        for i in range(window, len(rewards) - window):
            recent_std = np.std(rewards[i:i+window])
            if recent_std < 0.1 * np.std(rewards[:i]):  # Converged when std drops significantly
                return i
        
        return len(rewards)
    
    def _create_radar_chart(self):
        """Create radar chart comparing paradigms"""
        # This is a simplified version - would need more complex implementation for full radar chart
        plt.text(0.5, 0.5, 'Radar Chart\n(Simplified)', ha='center', va='center')
        plt.title('DL vs RL Comparison')
    
    def _plot_performance_complexity(self):
        """Plot performance vs model complexity"""
        plt.text(0.5, 0.5, 'Performance vs\nComplexity', ha='center', va='center')
        plt.title('Model Complexity Analysis')
    
    def _plot_training_times(self):
        """Plot training time comparison"""
        all_times = []
        all_names = []
        
        for model_name, metrics in self.results['deep_learning'].items():
            if metrics.get('training_time'):
                all_times.append(metrics['training_time'])
                all_names.append(f"DL-{model_name}")
        
        for agent_name, metrics in self.results['reinforcement_learning'].items():
            if metrics.get('training_time'):
                all_times.append(metrics['training_time'])
                all_names.append(f"RL-{agent_name}")
        
        if all_times:
            plt.bar(all_names, all_times)
            plt.title('Training Time Comparison')
            plt.xticks(rotation=45)
            plt.ylabel('Time (seconds)')
        else:
            plt.text(0.5, 0.5, 'No Training\nTime Data', ha='center', va='center')
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on evaluation results"""
        recommendations = []
        
        # Deep Learning recommendations
        if self.results['deep_learning']:
            best_dl = min(self.results['deep_learning'].items(), 
                         key=lambda x: x[1].get('mae', float('inf')))
            recommendations.append(f"Best DL model for prediction: {best_dl[0]} (MAE: {best_dl[1].get('mae', 0):.4f})")
        
        # RL recommendations
        if self.results['reinforcement_learning']:
            best_rl = max(self.results['reinforcement_learning'].items(), 
                         key=lambda x: x[1].get('average_reward', -float('inf')))
            recommendations.append(f"Best RL agent for control: {best_rl[0]} (Reward: {best_rl[1].get('average_reward', 0):.2f})")
        
        # General recommendations
        recommendations.extend([
            "Use deep learning models for accurate energy consumption forecasting",
            "Use reinforcement learning agents for real-time energy management decisions",
            "Consider hybrid approaches combining both paradigms",
            "Implement continuous learning for model adaptation",
            "Monitor model performance and retrain periodically"
        ])
        
        return recommendations

# Example usage
if __name__ == "__main__":
    # Initialize evaluation framework
    evaluator = EvaluationFramework()
    
    # Example: Evaluate a deep learning model
    # (In practice, you would get these from your trained models)
    np.random.seed(42)
    y_true_example = np.random.normal(3.0, 1.0, 1000)
    y_pred_example = y_true_example + np.random.normal(0, 0.2, 1000)
    
    evaluator.evaluate_deep_learning_model(
        'lstm', y_true_example, y_pred_example, 
        training_time=120.5, model_params=50000
    )
    
    # Example: Evaluate an RL agent
    training_history_example = {
        'rewards': list(np.random.normal(100, 20, 500)),
        'episodes': list(range(500))
    }
    
    evaluation_results_example = [
        {
            'total_reward': np.random.normal(120, 10),
            'energy_consumed': np.random.normal(2.8, 0.3),
            'comfort_violations': np.random.poisson(2),
            'avg_solar_usage': np.random.uniform(0.5, 1.5)
        }
        for _ in range(10)
    ]
    
    evaluator.evaluate_rl_agent(
        'dqn', training_history_example, evaluation_results_example,
        training_time=300.0
    )
    
    # Generate comprehensive analysis
    evaluator.compare_deep_learning_models()
    evaluator.compare_rl_agents()
    evaluator.cross_paradigm_comparison()
    evaluator.visualize_results()
    evaluator.generate_comprehensive_report()
    evaluator.save_results()
    
    print("\nEvaluation framework demonstration completed!")
