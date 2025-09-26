import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import json
import warnings
warnings.filterwarnings('ignore')

class MicrogridManager:
    """
    Comprehensive Microgrid Management System
    Integrates solar generation, grid power, battery storage, and load management
    Uses AI models for optimal energy source selection and load scheduling
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        # Default configuration
        self.config = {
            'solar_capacity': 10.0,  # kW
            'battery_capacity': 20.0,  # kWh
            'battery_efficiency': 0.95,
            'solar_efficiency': 0.85,
            'grid_connection': True,
            'max_grid_import': 15.0,  # kW
            'max_grid_export': 8.0,   # kW
            'battery_min_soc': 0.2,   # 20% minimum state of charge
            'battery_max_soc': 0.95,  # 95% maximum state of charge
            'grid_sell_price': 0.08,  # $/kWh
            'grid_buy_price': 0.12,   # $/kWh
            'demand_response_enabled': True,
            'load_shedding_enabled': True
        }
        
        if config:
            self.config.update(config)
        
        # System state
        self.current_state = {
            'battery_soc': 0.5,  # Start at 50% charge
            'solar_generation': 0.0,
            'load_demand': 0.0,
            'grid_import': 0.0,
            'grid_export': 0.0,
            'battery_charge': 0.0,
            'battery_discharge': 0.0,
            'timestamp': datetime.now()
        }
        
        # Historical data storage
        self.history = []
        
        # Load forecasting models (placeholders for integration)
        self.load_forecaster = None
        self.solar_forecaster = None
        self.price_forecaster = None
        
        # Energy management strategies
        self.strategies = {
            'cost_optimization': self._cost_optimization_strategy,
            'grid_independence': self._grid_independence_strategy,
            'peak_shaving': self._peak_shaving_strategy,
            'load_following': self._load_following_strategy,
            'demand_response': self._demand_response_strategy
        }
        
        self.current_strategy = 'cost_optimization'
    
    def update_forecasting_models(self, load_model=None, solar_model=None, price_model=None):
        """Update forecasting models for better decision making"""
        if load_model:
            self.load_forecaster = load_model
        if solar_model:
            self.solar_forecaster = solar_model
        if price_model:
            self.price_forecaster = price_model
    
    def set_strategy(self, strategy_name: str):
        """Set the energy management strategy"""
        if strategy_name in self.strategies:
            self.current_strategy = strategy_name
            print(f"Strategy set to: {strategy_name}")
        else:
            print(f"Unknown strategy: {strategy_name}")
            print(f"Available strategies: {list(self.strategies.keys())}")
    
    def step(self, solar_irradiance: float, load_demand: float, 
             grid_price: float = None, timestamp: datetime = None) -> Dict[str, float]:
        """
        Execute one time step of microgrid management
        
        Args:
            solar_irradiance: Solar irradiance (0-1, where 1 is peak sun)
            load_demand: Current load demand (kW)
            grid_price: Current grid electricity price ($/kWh)
            timestamp: Current timestamp
        
        Returns:
            Dictionary with power flows and system state
        """
        
        if timestamp is None:
            timestamp = datetime.now()
        
        if grid_price is None:
            grid_price = self._get_dynamic_grid_price(timestamp)
        
        # Calculate solar generation
        solar_generation = self._calculate_solar_generation(solar_irradiance, timestamp)
        
        # Update current state
        self.current_state.update({
            'solar_generation': solar_generation,
            'load_demand': load_demand,
            'timestamp': timestamp
        })
        
        # Execute current strategy
        power_flows = self.strategies[self.current_strategy](
            solar_generation, load_demand, grid_price, timestamp
        )
        
        # Update battery state of charge
        self._update_battery_soc(power_flows['battery_charge'], power_flows['battery_discharge'])
        
        # Update system state
        self.current_state.update(power_flows)
        
        # Store historical data
        history_entry = {
            'timestamp': timestamp,
            'solar_generation': solar_generation,
            'load_demand': load_demand,
            'grid_price': grid_price,
            'battery_soc': self.current_state['battery_soc'],
            **power_flows
        }
        self.history.append(history_entry)
        
        return power_flows
    
    def _calculate_solar_generation(self, irradiance: float, timestamp: datetime) -> float:
        """Calculate solar power generation based on irradiance and time"""
        # Base generation from irradiance
        base_generation = self.config['solar_capacity'] * irradiance * self.config['solar_efficiency']
        
        # Apply time-of-day effects (simplified)
        hour = timestamp.hour
        if 6 <= hour <= 18:  # Daylight hours
            time_factor = 1.0
        else:
            time_factor = 0.0  # No solar at night
        
        return base_generation * time_factor
    
    def _get_dynamic_grid_price(self, timestamp: datetime) -> float:
        """Calculate dynamic grid price based on time of day"""
        hour = timestamp.hour
        base_price = self.config['grid_buy_price']
        
        # Time-of-use pricing
        if 17 <= hour <= 21:  # Peak hours
            return base_price * 1.5
        elif 22 <= hour <= 6:  # Off-peak hours
            return base_price * 0.7
        else:  # Standard hours
            return base_price
    
    def _update_battery_soc(self, charge_power: float, discharge_power: float):
        """Update battery state of charge"""
        # Convert power to energy (assuming 1-hour time step)
        charge_energy = charge_power * self.config['battery_efficiency']
        discharge_energy = discharge_power / self.config['battery_efficiency']
        
        # Update SOC
        net_energy = charge_energy - discharge_energy
        soc_change = net_energy / self.config['battery_capacity']
        
        new_soc = self.current_state['battery_soc'] + soc_change
        self.current_state['battery_soc'] = np.clip(
            new_soc, self.config['battery_min_soc'], self.config['battery_max_soc']
        )
    
    def _cost_optimization_strategy(self, solar_gen: float, load_demand: float, 
                                  grid_price: float, timestamp: datetime) -> Dict[str, float]:
        """Strategy focused on minimizing energy costs"""
        
        # Initialize power flows
        power_flows = {
            'grid_import': 0.0,
            'grid_export': 0.0,
            'battery_charge': 0.0,
            'battery_discharge': 0.0,
            'load_served': 0.0,
            'curtailed_solar': 0.0
        }
        
        # Available battery energy
        available_battery = (self.current_state['battery_soc'] - self.config['battery_min_soc']) * self.config['battery_capacity']
        battery_space = (self.config['battery_max_soc'] - self.current_state['battery_soc']) * self.config['battery_capacity']
        
        # Step 1: Try to meet load with solar
        solar_for_load = min(solar_gen, load_demand)
        remaining_load = load_demand - solar_for_load
        excess_solar = solar_gen - solar_for_load
        
        power_flows['load_served'] = solar_for_load
        
        # Step 2: Handle remaining load
        if remaining_load > 0:
            # Decide between battery and grid based on cost
            if grid_price > self.config['grid_sell_price'] * 1.2 and available_battery > 0:
                # Use battery if grid is expensive
                battery_use = min(remaining_load, available_battery)
                power_flows['battery_discharge'] = battery_use
                power_flows['load_served'] += battery_use
                remaining_load -= battery_use
            
            # Use grid for remaining load
            if remaining_load > 0:
                grid_import = min(remaining_load, self.config['max_grid_import'])
                power_flows['grid_import'] = grid_import
                power_flows['load_served'] += grid_import
        
        # Step 3: Handle excess solar
        if excess_solar > 0:
            # Charge battery if there's space and it's economical
            if battery_space > 0 and grid_price > self.config['grid_sell_price']:
                battery_charge = min(excess_solar, battery_space)
                power_flows['battery_charge'] = battery_charge
                excess_solar -= battery_charge
            
            # Export remaining solar to grid
            if excess_solar > 0:
                grid_export = min(excess_solar, self.config['max_grid_export'])
                power_flows['grid_export'] = grid_export
                power_flows['curtailed_solar'] = excess_solar - grid_export
        
        return power_flows
    
    def _grid_independence_strategy(self, solar_gen: float, load_demand: float, 
                                  grid_price: float, timestamp: datetime) -> Dict[str, float]:
        """Strategy focused on maximizing grid independence"""
        
        power_flows = {
            'grid_import': 0.0,
            'grid_export': 0.0,
            'battery_charge': 0.0,
            'battery_discharge': 0.0,
            'load_served': 0.0,
            'curtailed_solar': 0.0
        }
        
        available_battery = (self.current_state['battery_soc'] - self.config['battery_min_soc']) * self.config['battery_capacity']
        battery_space = (self.config['battery_max_soc'] - self.current_state['battery_soc']) * self.config['battery_capacity']
        
        # Prioritize solar and battery over grid
        solar_for_load = min(solar_gen, load_demand)
        remaining_load = load_demand - solar_for_load
        excess_solar = solar_gen - solar_for_load
        
        power_flows['load_served'] = solar_for_load
        
        # Use battery for remaining load
        if remaining_load > 0 and available_battery > 0:
            battery_use = min(remaining_load, available_battery)
            power_flows['battery_discharge'] = battery_use
            power_flows['load_served'] += battery_use
            remaining_load -= battery_use
        
        # Only use grid as last resort
        if remaining_load > 0:
            power_flows['grid_import'] = min(remaining_load, self.config['max_grid_import'])
            power_flows['load_served'] += power_flows['grid_import']
        
        # Always charge battery with excess solar
        if excess_solar > 0 and battery_space > 0:
            battery_charge = min(excess_solar, battery_space)
            power_flows['battery_charge'] = battery_charge
            excess_solar -= battery_charge
        
        # Minimize grid export (prefer curtailment for grid independence)
        if excess_solar > 0:
            power_flows['curtailed_solar'] = excess_solar
        
        return power_flows
    
    def _peak_shaving_strategy(self, solar_gen: float, load_demand: float, 
                             grid_price: float, timestamp: datetime) -> Dict[str, float]:
        """Strategy focused on reducing peak grid demand"""
        
        # Define peak threshold (could be dynamic based on historical data)
        peak_threshold = 8.0  # kW
        
        power_flows = self._cost_optimization_strategy(solar_gen, load_demand, grid_price, timestamp)
        
        # If grid import exceeds peak threshold, use battery to reduce it
        if power_flows['grid_import'] > peak_threshold:
            excess_import = power_flows['grid_import'] - peak_threshold
            available_battery = (self.current_state['battery_soc'] - self.config['battery_min_soc']) * self.config['battery_capacity']
            
            battery_use = min(excess_import, available_battery)
            power_flows['battery_discharge'] += battery_use
            power_flows['grid_import'] -= battery_use
        
        return power_flows
    
    def _load_following_strategy(self, solar_gen: float, load_demand: float, 
                               grid_price: float, timestamp: datetime) -> Dict[str, float]:
        """Strategy that follows load demand patterns"""
        
        # Simple load following - try to match generation to load
        power_flows = {
            'grid_import': 0.0,
            'grid_export': 0.0,
            'battery_charge': 0.0,
            'battery_discharge': 0.0,
            'load_served': load_demand,
            'curtailed_solar': 0.0
        }
        
        net_demand = load_demand - solar_gen
        
        if net_demand > 0:  # Load exceeds generation
            # Use battery first, then grid
            available_battery = (self.current_state['battery_soc'] - self.config['battery_min_soc']) * self.config['battery_capacity']
            battery_use = min(net_demand, available_battery)
            
            power_flows['battery_discharge'] = battery_use
            power_flows['grid_import'] = net_demand - battery_use
        
        else:  # Generation exceeds load
            excess_gen = -net_demand
            battery_space = (self.config['battery_max_soc'] - self.current_state['battery_soc']) * self.config['battery_capacity']
            
            battery_charge = min(excess_gen, battery_space)
            power_flows['battery_charge'] = battery_charge
            power_flows['grid_export'] = excess_gen - battery_charge
        
        return power_flows
    
    def _demand_response_strategy(self, solar_gen: float, load_demand: float, 
                                grid_price: float, timestamp: datetime) -> Dict[str, float]:
        """Strategy that responds to grid price signals"""
        
        # Adjust load based on price signals
        if grid_price > self.config['grid_buy_price'] * 1.3:  # High price
            # Reduce load by 20% if possible
            adjusted_load = load_demand * 0.8
        elif grid_price < self.config['grid_buy_price'] * 0.8:  # Low price
            # Increase load by 10% if beneficial (e.g., charge battery)
            adjusted_load = load_demand * 1.1
        else:
            adjusted_load = load_demand
        
        # Use cost optimization with adjusted load
        return self._cost_optimization_strategy(solar_gen, adjusted_load, grid_price, timestamp)
    
    def simulate_day(self, solar_profile: List[float], load_profile: List[float], 
                    price_profile: List[float] = None, start_time: datetime = None) -> pd.DataFrame:
        """
        Simulate a full day of microgrid operation
        
        Args:
            solar_profile: Hourly solar irradiance values (0-1)
            load_profile: Hourly load demand values (kW)
            price_profile: Hourly grid prices ($/kWh)
            start_time: Starting timestamp
        
        Returns:
            DataFrame with hourly simulation results
        """
        
        if start_time is None:
            start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        
        if price_profile is None:
            price_profile = [self._get_dynamic_grid_price(start_time + timedelta(hours=h)) 
                           for h in range(len(solar_profile))]
        
        results = []
        
        for hour, (solar, load, price) in enumerate(zip(solar_profile, load_profile, price_profile)):
            timestamp = start_time + timedelta(hours=hour)
            power_flows = self.step(solar, load, price, timestamp)
            
            # Calculate costs and savings
            grid_cost = power_flows['grid_import'] * price
            grid_revenue = power_flows['grid_export'] * self.config['grid_sell_price']
            net_cost = grid_cost - grid_revenue
            
            result = {
                'hour': hour,
                'timestamp': timestamp,
                'solar_irradiance': solar,
                'solar_generation': power_flows.get('solar_generation', self.current_state['solar_generation']),
                'load_demand': load,
                'load_served': power_flows['load_served'],
                'battery_soc': self.current_state['battery_soc'],
                'grid_import': power_flows['grid_import'],
                'grid_export': power_flows['grid_export'],
                'battery_charge': power_flows['battery_charge'],
                'battery_discharge': power_flows['battery_discharge'],
                'curtailed_solar': power_flows['curtailed_solar'],
                'grid_price': price,
                'grid_cost': grid_cost,
                'grid_revenue': grid_revenue,
                'net_cost': net_cost
            }
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def analyze_performance(self, simulation_results: pd.DataFrame) -> Dict[str, float]:
        """Analyze microgrid performance from simulation results"""
        
        total_load = simulation_results['load_demand'].sum()
        total_solar = simulation_results['solar_generation'].sum()
        total_grid_import = simulation_results['grid_import'].sum()
        total_grid_export = simulation_results['grid_export'].sum()
        total_cost = simulation_results['net_cost'].sum()
        total_curtailed = simulation_results['curtailed_solar'].sum()
        
        # Calculate key performance indicators
        solar_utilization = (total_solar - total_curtailed) / max(total_solar, 0.001)
        grid_independence = 1 - (total_grid_import / max(total_load, 0.001))
        energy_efficiency = total_load / max(total_solar + total_grid_import, 0.001)
        
        # Battery utilization
        battery_cycles = (simulation_results['battery_charge'].sum() + 
                         simulation_results['battery_discharge'].sum()) / (2 * self.config['battery_capacity'])
        
        # Peak demand reduction
        max_grid_import = simulation_results['grid_import'].max()
        avg_grid_import = simulation_results['grid_import'].mean()
        peak_reduction = 1 - (max_grid_import / max(total_load / len(simulation_results), 0.001))
        
        performance_metrics = {
            'total_energy_cost': total_cost,
            'solar_utilization_rate': solar_utilization,
            'grid_independence_rate': grid_independence,
            'energy_efficiency': energy_efficiency,
            'battery_cycles_per_day': battery_cycles,
            'peak_demand_reduction': peak_reduction,
            'total_solar_generated': total_solar,
            'total_load_served': simulation_results['load_served'].sum(),
            'total_grid_import': total_grid_import,
            'total_grid_export': total_grid_export,
            'total_curtailed_solar': total_curtailed,
            'max_grid_import': max_grid_import,
            'avg_grid_import': avg_grid_import
        }
        
        return performance_metrics
    
    def visualize_simulation(self, simulation_results: pd.DataFrame):
        """Create comprehensive visualization of simulation results"""
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        hours = simulation_results['hour']
        
        # Power flows
        axes[0, 0].plot(hours, simulation_results['solar_generation'], label='Solar Generation', color='orange')
        axes[0, 0].plot(hours, simulation_results['load_demand'], label='Load Demand', color='blue')
        axes[0, 0].plot(hours, simulation_results['grid_import'], label='Grid Import', color='red')
        axes[0, 0].plot(hours, simulation_results['grid_export'], label='Grid Export', color='green')
        axes[0, 0].set_title('Power Flows')
        axes[0, 0].set_ylabel('Power (kW)')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Battery state of charge
        axes[0, 1].plot(hours, simulation_results['battery_soc'] * 100, color='purple')
        axes[0, 1].set_title('Battery State of Charge')
        axes[0, 1].set_ylabel('SOC (%)')
        axes[0, 1].grid(True)
        
        # Battery power flows
        axes[1, 0].plot(hours, simulation_results['battery_charge'], label='Charging', color='green')
        axes[1, 0].plot(hours, -simulation_results['battery_discharge'], label='Discharging', color='red')
        axes[1, 0].set_title('Battery Power Flows')
        axes[1, 0].set_ylabel('Power (kW)')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Grid price and costs
        axes[1, 1].plot(hours, simulation_results['grid_price'], label='Grid Price', color='black')
        axes[1, 1].set_ylabel('Price ($/kWh)', color='black')
        axes[1, 1].tick_params(axis='y', labelcolor='black')
        
        ax2 = axes[1, 1].twinx()
        ax2.bar(hours, simulation_results['net_cost'], alpha=0.3, color='red', label='Net Cost')
        ax2.set_ylabel('Cost ($)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        axes[1, 1].set_title('Grid Price and Costs')
        axes[1, 1].grid(True)
        
        # Energy balance
        axes[2, 0].stackplot(hours, 
                           simulation_results['solar_generation'],
                           simulation_results['grid_import'],
                           labels=['Solar', 'Grid Import'],
                           colors=['orange', 'red'], alpha=0.7)
        axes[2, 0].plot(hours, simulation_results['load_demand'], 'b-', linewidth=2, label='Load Demand')
        axes[2, 0].set_title('Energy Balance')
        axes[2, 0].set_ylabel('Energy (kWh)')
        axes[2, 0].set_xlabel('Hour of Day')
        axes[2, 0].legend()
        axes[2, 0].grid(True)
        
        # Cumulative costs
        axes[2, 1].plot(hours, simulation_results['net_cost'].cumsum(), color='red')
        axes[2, 1].set_title('Cumulative Energy Costs')
        axes[2, 1].set_ylabel('Cumulative Cost ($)')
        axes[2, 1].set_xlabel('Hour of Day')
        axes[2, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def compare_strategies(self, solar_profile: List[float], load_profile: List[float], 
                          price_profile: List[float] = None) -> pd.DataFrame:
        """Compare performance of different strategies"""
        
        strategies_to_test = list(self.strategies.keys())
        comparison_results = []
        
        for strategy in strategies_to_test:
            # Reset system state
            self.current_state['battery_soc'] = 0.5
            self.history = []
            
            # Set strategy and simulate
            self.set_strategy(strategy)
            results = self.simulate_day(solar_profile, load_profile, price_profile)
            performance = self.analyze_performance(results)
            
            comparison_results.append({
                'strategy': strategy,
                **performance
            })
        
        comparison_df = pd.DataFrame(comparison_results)
        
        print("\nStrategy Comparison Results:")
        print("="*60)
        print(comparison_df[['strategy', 'total_energy_cost', 'grid_independence_rate', 
                           'solar_utilization_rate', 'peak_demand_reduction']].to_string(index=False))
        
        return comparison_df
    
    def export_results(self, simulation_results: pd.DataFrame, filename: str = None):
        """Export simulation results to CSV"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"microgrid_simulation_{timestamp}.csv"
        
        simulation_results.to_csv(filename, index=False)
        print(f"Results exported to: {filename}")
    
    def save_configuration(self, filename: str = None):
        """Save current microgrid configuration"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"microgrid_config_{timestamp}.json"
        
        config_data = {
            'config': self.config,
            'current_strategy': self.current_strategy,
            'current_state': {k: v for k, v in self.current_state.items() 
                            if k != 'timestamp'}  # Exclude timestamp for JSON serialization
        }
        
        with open(filename, 'w') as f:
            json.dump(config_data, f, indent=2)
        
        print(f"Configuration saved to: {filename}")

# Example usage and testing
if __name__ == "__main__":
    # Create microgrid manager
    microgrid = MicrogridManager()
    
    # Create sample daily profiles
    # Solar profile (typical sunny day)
    solar_profile = [0, 0, 0, 0, 0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0,
                    1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0, 0, 0, 0, 0]
    
    # Load profile (typical residential)
    load_profile = [2.0, 1.8, 1.5, 1.3, 1.5, 2.0, 3.0, 4.0, 3.5, 3.0, 2.8, 2.5,
                   2.3, 2.5, 2.8, 3.2, 4.5, 6.0, 5.5, 4.8, 4.0, 3.5, 3.0, 2.5]
    
    print("Microgrid Management System Demonstration")
    print("="*50)
    
    # Test cost optimization strategy
    print("\nTesting Cost Optimization Strategy:")
    microgrid.set_strategy('cost_optimization')
    results_cost = microgrid.simulate_day(solar_profile, load_profile)
    performance_cost = microgrid.analyze_performance(results_cost)
    
    print(f"Total Energy Cost: ${performance_cost['total_energy_cost']:.2f}")
    print(f"Grid Independence: {performance_cost['grid_independence_rate']:.1%}")
    print(f"Solar Utilization: {performance_cost['solar_utilization_rate']:.1%}")
    
    # Visualize results
    microgrid.visualize_simulation(results_cost)
    
    # Compare all strategies
    print("\nComparing All Strategies:")
    strategy_comparison = microgrid.compare_strategies(solar_profile, load_profile)
    
    # Export results
    microgrid.export_results(results_cost)
    microgrid.save_configuration()
    
    print("\nMicrogrid management system demonstration completed!")
