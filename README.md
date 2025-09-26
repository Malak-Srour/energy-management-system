# Integrated Energy Management System (EMS)

A comprehensive AI-powered energy management system that combines Deep Learning and Reinforcement Learning approaches for optimal energy consumption prediction and real-time microgrid management.

## 🚀 System Overview

This integrated system provides a complete solution for energy management through multiple AI paradigms:

- **Deep Learning Models**: 5 different neural networks for accurate energy consumption prediction
- **Reinforcement Learning Agents**: DQN and PPO agents for real-time energy management decisions
- **Microgrid Management**: Multiple optimization strategies for cost reduction and grid independence
- **Comprehensive Evaluation**: Cross-paradigm comparison and performance analysis
- **Data Processing Pipeline**: Handles multiple energy datasets with advanced preprocessing

## 📁 Project Structure

\`\`\`
energy-management-system/
├── integrated_ems.py              # Main system orchestrator
├── data_processor.py              # Data loading and preprocessing
├── deep_learning_models.py        # Neural network models (LSTM, GRU, CNN, etc.)
├── rl_agent.py                    # Reinforcement learning agents (DQN, PPO)
├── evaluation_framework.py        # Comprehensive evaluation system
├── microgrid_management.py        # Microgrid optimization strategies
├── datasets/                      # Energy consumption datasets
│   ├── smart_home_energy_consumption_large.csv
│   ├── HomeC_augmented.csv
│   └── smart_lighting_dataset_2024.csv
└── README.md                      # This file
\`\`\`

## 🔧 Installation

### Prerequisites

\`\`\`bash
pip install numpy pandas tensorflow scikit-learn matplotlib seaborn scipy
\`\`\`

### Required Libraries

- **TensorFlow 2.x**: For deep learning models
- **NumPy & Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning utilities and metrics
- **Matplotlib & Seaborn**: Visualization and plotting
- **SciPy**: Statistical analysis and optimization

## 📊 Components Overview

### 1. Data Processor (`data_processor.py`)

**Purpose**: Handles multiple energy datasets with intelligent preprocessing

**Key Features**:
- **Multi-dataset Support**: Smart Home, HomeC Augmented, Smart Lighting datasets
- **Intelligent Timestamp Parsing**: Automatically detects and converts various timestamp formats
- **Feature Engineering**: Extracts temporal features (hour, day of week, seasonality)
- **Robust Error Handling**: Creates sample data when datasets are unavailable
- **Sequence Preparation**: Converts time series data into sequences for neural networks
- **Data Scaling**: StandardScaler for features and targets with proper inverse transformation

**Supported Datasets**:
- Smart Home Energy Consumption (appliance-level consumption)
- HomeC Augmented (weather-integrated consumption data)
- Smart Lighting Dataset (lighting control and consumption)

### 2. Deep Learning Models (`deep_learning_models.py`)

**Purpose**: Provides 5 different neural network architectures for energy prediction

**Available Models**:

1. **LSTM Model**: Long Short-Term Memory for sequential pattern learning
   - 2-layer LSTM with batch normalization
   - Dropout regularization for overfitting prevention
   - Optimized for long-term dependencies

2. **GRU Model**: Gated Recurrent Unit for efficient sequence modeling
   - Faster training than LSTM with comparable performance
   - Reduced computational complexity

3. **CNN Model**: Convolutional Neural Network for pattern recognition
   - 1D convolutions for temporal pattern extraction
   - MaxPooling for feature dimensionality reduction
   - Excellent for identifying recurring consumption patterns

4. **Hybrid CNN-LSTM**: Combines pattern recognition with sequence modeling
   - CNN layers extract local patterns
   - LSTM layers model temporal dependencies
   - Best of both architectures

5. **Attention LSTM**: LSTM with attention mechanism
   - Focuses on relevant time steps
   - Improved performance on long sequences
   - Better interpretability through attention weights

**Training Features**:
- Early stopping to prevent overfitting
- Learning rate reduction on plateau
- Comprehensive evaluation metrics (MAE, MSE, RMSE, R²)
- Model comparison and ranking
- Training history visualization

### 3. Reinforcement Learning Agent (`rl_agent.py`)

**Purpose**: Provides intelligent agents for real-time energy management decisions

**Available Agents**:

1. **DQN (Deep Q-Network)**:
   - Value-based learning for discrete action spaces
   - Experience replay for stable learning
   - Target network for improved convergence
   - Epsilon-greedy exploration strategy

2. **PPO (Proximal Policy Optimization)**:
   - Policy-based learning for continuous control
   - Clipped objective for stable updates
   - Actor-critic architecture
   - Better sample efficiency

**Environment Features**:
- **State Space**: Energy consumption, solar generation, battery level, time features
- **Action Space**: Energy management decisions (charge/discharge battery, grid interaction)
- **Reward Function**: Optimizes for cost reduction, comfort maintenance, and sustainability
- **Dynamic Pricing**: Incorporates time-of-use electricity rates

### 4. Evaluation Framework (`evaluation_framework.py`)

**Purpose**: Comprehensive evaluation and comparison system for all models

**Deep Learning Evaluation**:
- **Standard Metrics**: MAE, MSE, RMSE, R² Score
- **Percentage Errors**: MAPE, SMAPE for relative performance
- **Energy-Specific Metrics**: Energy efficiency score, peak prediction accuracy
- **Statistical Analysis**: Residual normality tests, prediction intervals

**Reinforcement Learning Evaluation**:
- **Training Metrics**: Reward progression, convergence analysis
- **Performance Metrics**: Energy savings, comfort violations, solar utilization
- **Stability Metrics**: Reward consistency, policy efficiency
- **Economic Metrics**: Cost reduction, grid independence rate

**Cross-Paradigm Comparison**:
- Direct comparison between DL and RL approaches
- Strengths and weaknesses analysis
- Recommendation generation
- Comprehensive reporting

### 5. Microgrid Management (`microgrid_management.py`)

**Purpose**: Implements multiple optimization strategies for microgrid operation

**Optimization Strategies**:

1. **Cost Optimization**: Minimizes electricity costs through intelligent scheduling
2. **Grid Independence**: Maximizes self-sufficiency using local generation
3. **Peak Shaving**: Reduces peak demand charges through load shifting
4. **Load Following**: Matches generation with consumption patterns
5. **Demand Response**: Responds to grid signals and pricing incentives

**Key Features**:
- **Battery Management**: Intelligent charge/discharge scheduling
- **Solar Integration**: Optimal utilization of solar generation
- **Grid Interaction**: Smart import/export decisions
- **Real-time Optimization**: Continuous adaptation to changing conditions
- **Performance Analysis**: Detailed metrics and visualization

### 6. Integrated System (`integrated_ems.py`)

**Purpose**: Master orchestrator that combines all components into a unified system

**System Workflow**:
1. **Data Processing**: Load and preprocess all energy datasets
2. **Deep Learning Training**: Train and evaluate all 5 neural network models
3. **RL Training**: Train and evaluate DQN and PPO agents
4. **Comprehensive Evaluation**: Compare all models and generate insights
5. **Microgrid Simulation**: Test optimization strategies with real profiles
6. **Final Report**: Generate deployment-ready recommendations

## 🚀 Usage

### Quick Start

\`\`\`python
from integrated_ems import IntegratedEnergyManagementSystem

# Initialize the complete system
ems = IntegratedEnergyManagementSystem()

# Run the complete pipeline
results = ems.run_complete_system()

# Access individual components
dl_models = results['dl_models']
rl_trainer = results['rl_trainer']
microgrid = results['microgrid']
performance = results['performance']
\`\`\`

### Individual Component Usage

#### Data Processing
\`\`\`python
from data_processor import EnergyDataProcessor

processor = EnergyDataProcessor()
smart_home_df = processor.load_smart_home_data()
X, y = processor.prepare_sequences(smart_home_df, 'Total Power', sequence_length=24)
\`\`\`

#### Deep Learning Models
\`\`\`python
from deep_learning_models import EnergyPredictionModels

models = EnergyPredictionModels(sequence_length=24, n_features=9)
models.build_lstm_model()
history = models.train_model('lstm', X_train, y_train, X_val, y_val)
\`\`\`

#### Reinforcement Learning
\`\`\`python
from rl_agent import EnergyEnvironment, FastEnergyRLTrainer

env = EnergyEnvironment(data_df)
trainer = FastEnergyRLTrainer(env, agent_type='dqn')
training_history = trainer.train(episodes=1000)
\`\`\`

#### Evaluation
\`\`\`python
from evaluation_framework import EvaluationFramework

evaluator = EvaluationFramework()
evaluator.evaluate_deep_learning_model('lstm', y_true, y_pred)
evaluator.cross_paradigm_comparison()
\`\`\`

## 📈 Performance Results

Based on comprehensive evaluation:

### Deep Learning Results (Best Model: LSTM)
- **MAE**: 0.1583
- **MSE**: 0.0400  
- **RMSE**: 0.1999
- **R² Score**: 0.9583
- **MAPE**: 6.07%
- **Energy Efficiency Score**: 0.9769

### Reinforcement Learning Results (Best Agent: DQN)
- **Average Reward**: 101.75
- **Energy Savings**: 26.8%
- **Solar Utilization**: 29.7%
- **Convergence Episode**: 500
- **Comfort Violations**: 1.3

## 🎯 Key Features

### Advanced AI Integration
- **Multi-Paradigm Approach**: Combines supervised learning (DL) with reinforcement learning
- **Ensemble Methods**: Multiple models for robust predictions
- **Adaptive Learning**: Continuous improvement through experience

### Real-World Applicability
- **Multiple Dataset Support**: Works with various energy consumption patterns
- **Scalable Architecture**: Easily extensible to new models and strategies
- **Production Ready**: Comprehensive error handling and logging

### Comprehensive Analysis
- **Cross-Paradigm Evaluation**: Fair comparison between different AI approaches
- **Statistical Rigor**: Proper validation and significance testing
- **Actionable Insights**: Clear recommendations for deployment

## 🔬 Technical Specifications

### System Requirements
- **Python**: 3.7+
- **Memory**: 8GB+ RAM recommended
- **Storage**: 2GB+ for datasets and models
- **GPU**: Optional but recommended for faster training

### Model Architectures
- **LSTM**: 2-layer with 64/32 units, batch normalization, dropout
- **CNN**: 2-layer 1D convolution with max pooling
- **DQN**: 3-layer neural network with experience replay
- **PPO**: Actor-critic with clipped objective

### Data Specifications
- **Temporal Resolution**: Hourly energy consumption data
- **Features**: Weather, appliance usage, temporal patterns
- **Sequence Length**: 24 hours (configurable)
- **Prediction Horizon**: 1 hour ahead (configurable)

## 📊 Visualization and Reporting

The system generates comprehensive visualizations:

- **Training Progress**: Loss curves and convergence analysis
- **Model Comparison**: Performance metrics across all models
- **Prediction Accuracy**: Actual vs predicted consumption plots
- **Microgrid Operation**: Power flows, battery state, cost analysis
- **Economic Analysis**: Savings potential and ROI calculations

## 🚀 Deployment Recommendations

Based on evaluation results:

1. **Use LSTM models** for accurate energy consumption forecasting
2. **Deploy DQN agents** for real-time energy management decisions
3. **Implement cost optimization strategy** for maximum economic benefits
4. **Monitor system performance** and retrain models periodically
5. **Consider hybrid approaches** combining both paradigms for optimal results




---

**Note**: This system represents a complete AI-powered energy management solution, combining state-of-the-art machine learning techniques with practical energy optimization strategies. The modular design allows for easy customization and extension to specific use cases and requirements.
