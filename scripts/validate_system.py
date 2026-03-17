#!/usr/bin/env python3
"""
Script to validate the shrimp counting system.

This script provides a command-line interface to validate the system
components, configuration, and dependencies.
"""

import os
import sys
import logging
import argparse
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tools.data_validator import DataValidator
from tools.performance_monitor import PerformanceMonitor
from core.logging import setup_logging
from core.config import config

# Setup logging
setup_logging()

logger = logging.getLogger(__name__)


def main():
    """Main entry point for system validation."""
    parser = argparse.ArgumentParser(description='Validate the Shrimp Counting system')
    
    parser.add_argument(
        '--dataset',
        type=Path,
        help='Path to dataset to validate'
    )
    
    parser.add_argument(
        '--config',
        type=Path,
        default=project_root / 'config.json',
        help='Path to configuration file (default: config.json)'
    )
    
    parser.add_argument(
        '--output',
        type=Path,
        help='Path to save validation report'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    try:
        # Create data validator
        data_validator = DataValidator()
        
        # Validate system health
        logger.info("Validating system health...")
        health_result = data_validator.validate_system_health()
        
        if not health_result['is_healthy']:
            logger.error("System health check failed")
            for error in health_result['errors']:
                logger.error(f"  - {error}")
        
        # Validate configuration
        if args.config.exists():
            logger.info(f"Validating configuration: {args.config}")
            config_result = data_validator.validate_configuration(args.config)
            
            if not config_result['is_valid']:
                logger.error("Configuration validation failed")
                for error in config_result['errors']:
                    logger.error(f"  - {error}")
        else:
            logger.warning(f"Configuration file not found: {args.config}")
            config_result = None
        
        # Validate dataset
        validation_results = {}
        
        if args.dataset and args.dataset.exists():
            logger.info(f"Validating dataset: {args.dataset}")
            dataset_result = data_validator.validate_dataset(args.dataset)
            validation_results['dataset'] = dataset_result
            
            if not dataset_result['is_valid']:
                logger.error("Dataset validation failed")
                for error in dataset_result['errors']:
                    logger.error(f"  - {error}")
        else:
            logger.warning(f"Dataset path not found or not specified: {args.dataset}")
        
        # Generate comprehensive report
        report = {
            'timestamp': '2023-01-01T00:00:00Z',  # Will be set by validator
            'system_health': health_result,
            'validation_results': validation_results
        }
        
        if config_result:
            report['validation_results']['configuration'] = config_result
        
        # Save report if requested
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            
            # Use data validator to generate full report
            full_report = data_validator.generate_validation_report(
                args.dataset if args.dataset and args.dataset.exists() else None,
                args.config if args.config.exists() else None
            )
            
            with open(args.output, 'w') as f:
                import json
                json.dump(full_report, f, indent=2)
            
            logger.info(f"Validation report saved to: {args.output}")
        
        # Print summary
        print("\n" + "="*60)
        print("SYSTEM VALIDATION SUMMARY")
        print("="*60)
        
        print(f"System Health: {'✓ PASS' if health_result['is_healthy'] else '✗ FAIL'}")
        if config_result:
            print(f"Configuration: {'✓ PASS' if config_result['is_valid'] else '✗ FAIL'}")
        
        if 'dataset' in validation_results:
            dataset_result = validation_results['dataset']
            print(f"Dataset: {'✓ PASS' if dataset_result['is_valid'] else '✗ FAIL'}")
        
        # Print errors and warnings
        all_errors = []
        all_warnings = []
        
        if not health_result['is_healthy']:
            all_errors.extend(health_result['errors'])
        
        if config_result and not config_result['is_valid']:
            all_errors.extend(config_result['errors'])
            all_warnings.extend(config_result['warnings'])
        
        if 'dataset' in validation_results:
            dataset_result = validation_results['dataset']
            if not dataset_result['is_valid']:
                all_errors.extend(dataset_result['errors'])
            all_warnings.extend(dataset_result['warnings'])
        
        if all_errors:
            print(f"\nErrors ({len(all_errors)}):")
            for error in all_errors:
                print(f"  - {error}")
        
        if all_warnings:
            print(f"\nWarnings ({len(all_warnings)}):")
            for warning in all_warnings:
                print(f"  - {warning}")
        
        print("="*60)
        
        # Cleanup
        data_validator.cleanup()
        
        # Exit with appropriate code
        success = (health_result['is_healthy'] and 
                  (not config_result or config_result['is_valid']) and
                  ('dataset' not in validation_results or validation_results['dataset']['is_valid']))
        
        sys.exit(0 if success else 1)
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()