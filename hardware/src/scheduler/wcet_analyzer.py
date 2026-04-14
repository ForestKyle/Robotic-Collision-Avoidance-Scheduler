"""
WCET (Worst-Case Execution Time) Measurement and Analysis Framework.

This module provides comprehensive tools for measuring, analyzing, and verifying
worst-case execution times of real-time tasks. Critical for proving real-time
guarantees in safety-critical systems.

Features:
- High-precision timing measurements using perf_counter
- Statistical analysis (min, max, mean, median, std dev, percentiles)
- Stress testing under different CPU loads and input complexities
- Confidence interval calculation
- Deadline verification with safety margins
- Thread-safe execution
- Export to JSON/CSV for further analysis
- Optional visualization (matplotlib)

Example:
    >>> from scheduler.wcet_analyzer import WCETAnalyzer
    >>>
    >>> # Define a task to measure
    >>> def vision_task():
    ...     # Simulate image processing
    ...     time.sleep(0.001)
    ...     return [1, 2, 3]
    >>>
    >>> # Create analyzer and measure WCET
    >>> analyzer = WCETAnalyzer()
    >>> results = analyzer.measure_wcet(vision_task, iterations=1000)
    >>>
    >>> # Get statistical analysis
    >>> stats = analyzer.statistical_analysis()
    >>> print(f"WCET (99th percentile): {stats['p99']:.3f} ms")
    >>>
    >>> # Verify deadline
    >>> is_safe = analyzer.verify_deadline(
    ...     wcet=stats['p99'],
    ...     deadline=10.0,
    ...     safety_margin=0.2
    ... )
    >>>
    >>> # Generate report
    >>> report = analyzer.generate_report()
    >>> analyzer.export_json("wcet_results.json")
"""

import time
import threading
import statistics
import json
import csv
import multiprocessing as mp
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Any, Dict, List, Tuple
from collections import defaultdict
from pathlib import Path
import sys
import os

# Optional dependencies
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


@dataclass
class WCETMeasurement:
    """
    Single WCET measurement result.

    Attributes:
        iteration: Measurement iteration number
        execution_time_ms: Measured execution time in milliseconds
        timestamp: When the measurement was taken
        cpu_load: CPU load during measurement (0-1, if measured)
        input_complexity: Input complexity level (if applicable)
    """
    iteration: int
    execution_time_ms: float
    timestamp: float
    cpu_load: Optional[float] = None
    input_complexity: Optional[str] = None


@dataclass
class WCETStatistics:
    """
    Statistical analysis of WCET measurements.

    Attributes:
        min_ms: Minimum execution time
        max_ms: Maximum execution time (observed WCET)
        mean_ms: Mean execution time
        median_ms: Median execution time
        std_dev_ms: Standard deviation
        p95_ms: 95th percentile
        p99_ms: 99th percentile
        p999_ms: 99.9th percentile
        sample_size: Number of measurements
        confidence_interval_95: 95% confidence interval for mean (lower, upper)
    """
    min_ms: float
    max_ms: float
    mean_ms: float
    median_ms: float
    std_dev_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    sample_size: int
    confidence_interval_95: Tuple[float, float] = (0.0, 0.0)


@dataclass
class StressTestResult:
    """
    Results from stress testing under different conditions.

    Attributes:
        condition_name: Name of test condition (e.g., "high_cpu_load")
        statistics: Statistical results for this condition
        measurements: List of all measurements
    """
    condition_name: str
    statistics: WCETStatistics
    measurements: List[WCETMeasurement] = field(default_factory=list)


class WCETAnalyzer:
    """
    Comprehensive WCET measurement and analysis framework.

    Provides tools to measure worst-case execution time of real-time tasks,
    perform statistical analysis, verify deadlines, and generate reports.

    Thread-safe and uses high-precision timers for accurate measurements.

    Example:
        >>> analyzer = WCETAnalyzer()
        >>> results = analyzer.measure_wcet(my_task, iterations=1000)
        >>> stats = analyzer.statistical_analysis()
        >>> print(f"WCET estimate (99th %ile): {stats.p99_ms:.3f} ms")
        >>>
        >>> # Verify against deadline
        >>> safe = analyzer.verify_deadline(stats.p99_ms, deadline=10.0)
        >>> if not safe:
        ...     print("WARNING: Task may miss deadline!")
    """

    def __init__(self, name: str = "WCET Analysis"):
        """
        Initialize WCET analyzer.

        Args:
            name: Name for this analysis session
        """
        self.name = name
        self.measurements: List[WCETMeasurement] = []
        self.stress_tests: Dict[str, StressTestResult] = {}
        self._lock = threading.Lock()
        self._statistics: Optional[WCETStatistics] = None

    def measure_wcet(
        self,
        task_function: Callable,
        iterations: int = 1000,
        warmup_iterations: int = 10,
        task_args: Tuple = (),
        task_kwargs: Dict = None,
        measure_cpu_load: bool = False,
        input_complexity: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[WCETMeasurement]:
        """
        Measure WCET by executing task multiple times.

        Performs warmup iterations to stabilize caches and branch prediction,
        then collects timing measurements using high-precision timers.

        Args:
            task_function: The task to measure (callable)
            iterations: Number of measurement iterations (default: 1000)
            warmup_iterations: Number of warmup runs before measurement (default: 10)
            task_args: Positional arguments to pass to task_function
            task_kwargs: Keyword arguments to pass to task_function
            measure_cpu_load: Whether to measure CPU load during execution
            input_complexity: Label for input complexity (e.g., "cluttered", "empty")
            progress_callback: Optional callback(current, total) for progress updates

        Returns:
            List of WCETMeasurement objects

        Example:
            >>> def image_processing(img_size):
            ...     # Process image
            ...     pass
            >>>
            >>> analyzer = WCETAnalyzer()
            >>> results = analyzer.measure_wcet(
            ...     image_processing,
            ...     iterations=500,
            ...     task_args=(640*480,),
            ...     input_complexity="high_res"
            ... )
        """
        if task_kwargs is None:
            task_kwargs = {}

        measurements = []

        # Warmup phase - stabilize caches, branch prediction, etc.
        print(f"[WCET] Running {warmup_iterations} warmup iterations...")
        for _ in range(warmup_iterations):
            try:
                task_function(*task_args, **task_kwargs)
            except Exception as e:
                print(f"[WCET] Warning: Task failed during warmup: {e}")

        # Measurement phase
        print(f"[WCET] Starting {iterations} measurement iterations...")
        for i in range(iterations):
            # Measure CPU load if requested
            cpu_load = None
            if measure_cpu_load:
                try:
                    import psutil
                    cpu_load = psutil.cpu_percent(interval=0) / 100.0
                except ImportError:
                    if i == 0:
                        print("[WCET] Warning: psutil not available for CPU load measurement")

            # High-precision timing
            start_time = time.perf_counter()
            timestamp = time.time()

            try:
                task_function(*task_args, **task_kwargs)
            except Exception as e:
                print(f"[WCET] Warning: Task failed at iteration {i}: {e}")
                continue

            end_time = time.perf_counter()

            # Calculate execution time in milliseconds
            execution_time_ms = (end_time - start_time) * 1000.0

            measurement = WCETMeasurement(
                iteration=i,
                execution_time_ms=execution_time_ms,
                timestamp=timestamp,
                cpu_load=cpu_load,
                input_complexity=input_complexity
            )
            measurements.append(measurement)

            # Progress callback
            if progress_callback and (i % 100 == 0 or i == iterations - 1):
                progress_callback(i + 1, iterations)

        # Store measurements
        with self._lock:
            self.measurements.extend(measurements)
            # Invalidate cached statistics
            self._statistics = None

        print(f"[WCET] Completed {len(measurements)} measurements")
        return measurements

    def statistical_analysis(
        self,
        measurements: Optional[List[WCETMeasurement]] = None
    ) -> WCETStatistics:
        """
        Perform statistical analysis on timing measurements.

        Calculates comprehensive statistics including min, max, mean, median,
        standard deviation, percentiles, and confidence intervals.

        Args:
            measurements: Measurements to analyze (uses stored measurements if None)

        Returns:
            WCETStatistics object with analysis results

        Example:
            >>> stats = analyzer.statistical_analysis()
            >>> print(f"Mean: {stats.mean_ms:.3f} ms")
            >>> print(f"WCET (99th): {stats.p99_ms:.3f} ms")
            >>> print(f"Std Dev: {stats.std_dev_ms:.3f} ms")
        """
        if measurements is None:
            with self._lock:
                measurements = self.measurements.copy()

        if not measurements:
            raise ValueError("No measurements available for analysis")

        # Extract execution times
        times = [m.execution_time_ms for m in measurements]

        # Calculate statistics
        min_ms = min(times)
        max_ms = max(times)
        mean_ms = statistics.mean(times)
        median_ms = statistics.median(times)
        std_dev_ms = statistics.stdev(times) if len(times) > 1 else 0.0

        # Calculate percentiles
        sorted_times = sorted(times)
        n = len(sorted_times)

        def percentile(data: List[float], p: float) -> float:
            """Calculate percentile using linear interpolation."""
            if not data:
                return 0.0
            k = (len(data) - 1) * p
            f = int(k)
            c = f + 1
            if c >= len(data):
                return data[-1]
            d0 = data[f] * (c - k)
            d1 = data[c] * (k - f)
            return d0 + d1

        p95_ms = percentile(sorted_times, 0.95)
        p99_ms = percentile(sorted_times, 0.99)
        p999_ms = percentile(sorted_times, 0.999)

        # Calculate 95% confidence interval for mean
        # Using t-distribution approximation
        if len(times) > 1:
            # For large samples (n > 30), use z-score of 1.96
            # For smaller samples, this is an approximation
            import math
            z_score = 1.96
            margin = z_score * (std_dev_ms / math.sqrt(len(times)))
            confidence_interval_95 = (mean_ms - margin, mean_ms + margin)
        else:
            confidence_interval_95 = (mean_ms, mean_ms)

        stats = WCETStatistics(
            min_ms=min_ms,
            max_ms=max_ms,
            mean_ms=mean_ms,
            median_ms=median_ms,
            std_dev_ms=std_dev_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            p999_ms=p999_ms,
            sample_size=len(times),
            confidence_interval_95=confidence_interval_95
        )

        # Cache statistics
        with self._lock:
            self._statistics = stats

        return stats

    def verify_deadline(
        self,
        wcet: float,
        deadline: float,
        safety_margin: float = 0.2
    ) -> bool:
        """
        Verify if WCET meets deadline with safety margin.

        Checks whether the measured WCET is within acceptable bounds of the
        deadline, accounting for a safety margin to handle measurement uncertainty.

        Args:
            wcet: Worst-case execution time in milliseconds
            deadline: Task deadline in milliseconds
            safety_margin: Safety margin as fraction of deadline (default: 0.2 = 20%)

        Returns:
            True if WCET meets deadline with safety margin, False otherwise

        Example:
            >>> stats = analyzer.statistical_analysis()
            >>> # Verify with 20% safety margin
            >>> is_safe = analyzer.verify_deadline(
            ...     wcet=stats.p99_ms,
            ...     deadline=10.0,
            ...     safety_margin=0.2
            ... )
            >>> if is_safe:
            ...     print("Task meets deadline!")
            ... else:
            ...     print("WARNING: Task may miss deadline!")
        """
        effective_deadline = deadline * (1 - safety_margin)
        meets_deadline = wcet <= effective_deadline

        print(f"\n[WCET] Deadline Verification:")
        print(f"  WCET:               {wcet:.3f} ms")
        print(f"  Deadline:           {deadline:.3f} ms")
        print(f"  Safety Margin:      {safety_margin*100:.1f}%")
        print(f"  Effective Deadline: {effective_deadline:.3f} ms")
        print(f"  Slack:              {effective_deadline - wcet:.3f} ms")
        print(f"  Status:             {'PASS' if meets_deadline else 'FAIL'}")

        return meets_deadline

    def stress_test_cpu_load(
        self,
        task_function: Callable,
        load_levels: List[float] = None,
        iterations_per_level: int = 200,
        task_args: Tuple = (),
        task_kwargs: Dict = None
    ) -> Dict[str, StressTestResult]:
        """
        Measure WCET under different CPU load conditions.

        Creates artificial CPU load at different levels and measures how
        task execution time varies. Useful for understanding worst-case
        scenarios in loaded systems.

        Args:
            task_function: The task to measure
            load_levels: List of CPU loads to test (0.0-1.0), default: [0.0, 0.3, 0.6, 0.9]
            iterations_per_level: Measurements per load level
            task_args: Arguments for task_function
            task_kwargs: Keyword arguments for task_function

        Returns:
            Dictionary mapping load level names to StressTestResult objects

        Example:
            >>> results = analyzer.stress_test_cpu_load(
            ...     vision_task,
            ...     load_levels=[0.0, 0.5, 0.8],
            ...     iterations_per_level=300
            ... )
            >>> for name, result in results.items():
            ...     print(f"{name}: {result.statistics.p99_ms:.3f} ms")
        """
        if load_levels is None:
            load_levels = [0.0, 0.3, 0.6, 0.9]

        if task_kwargs is None:
            task_kwargs = {}

        results = {}

        for load in load_levels:
            load_name = f"cpu_load_{int(load*100):02d}"
            print(f"\n[WCET] Testing under {int(load*100)}% CPU load...")

            # Start CPU stress if load > 0
            stress_process = None
            if load > 0:
                stress_process = self._create_cpu_stress(load)
                time.sleep(0.5)  # Let stress stabilize

            try:
                # Measure WCET under this load
                measurements = self.measure_wcet(
                    task_function,
                    iterations=iterations_per_level,
                    warmup_iterations=5,
                    task_args=task_args,
                    task_kwargs=task_kwargs,
                    measure_cpu_load=True,
                    input_complexity=load_name
                )

                # Analyze statistics
                stats = self.statistical_analysis(measurements)

                result = StressTestResult(
                    condition_name=load_name,
                    statistics=stats,
                    measurements=measurements
                )
                results[load_name] = result

            finally:
                # Stop stress
                if stress_process:
                    stress_process.terminate()
                    stress_process.join(timeout=1.0)

        with self._lock:
            self.stress_tests.update(results)

        return results

    def _create_cpu_stress(self, target_load: float) -> mp.Process:
        """
        Create a CPU stress process to simulate load.

        Args:
            target_load: Target CPU load (0.0-1.0)

        Returns:
            multiprocessing.Process running the stress
        """
        def stress_worker(load):
            """Worker that creates CPU load."""
            import time
            work_time = load * 0.01  # 10ms interval
            sleep_time = (1 - load) * 0.01

            while True:
                # Busy work
                start = time.perf_counter()
                while (time.perf_counter() - start) < work_time:
                    _ = sum(range(1000))
                # Sleep
                if sleep_time > 0:
                    time.sleep(sleep_time)

        process = mp.Process(target=stress_worker, args=(target_load,), daemon=True)
        process.start()
        return process

    def stress_test_input_complexity(
        self,
        task_function: Callable,
        complexity_configs: Dict[str, Dict[str, Any]],
        iterations_per_config: int = 200
    ) -> Dict[str, StressTestResult]:
        """
        Measure WCET under different input complexity scenarios.

        Tests how task execution time varies with input complexity.
        Useful for vision tasks (cluttered vs empty scenes), path planning
        (complex vs simple environments), etc.

        Args:
            task_function: The task to measure
            complexity_configs: Dict mapping complexity names to task kwargs
            iterations_per_config: Measurements per configuration

        Returns:
            Dictionary mapping config names to StressTestResult objects

        Example:
            >>> configs = {
            ...     'empty_scene': {'num_obstacles': 0},
            ...     'cluttered_scene': {'num_obstacles': 50},
            ...     'very_cluttered': {'num_obstacles': 200}
            ... }
            >>> results = analyzer.stress_test_input_complexity(
            ...     vision_task,
            ...     configs
            ... )
        """
        results = {}

        for config_name, config_kwargs in complexity_configs.items():
            print(f"\n[WCET] Testing input complexity: {config_name}...")

            # Measure WCET for this configuration
            measurements = self.measure_wcet(
                task_function,
                iterations=iterations_per_config,
                warmup_iterations=5,
                task_kwargs=config_kwargs,
                input_complexity=config_name
            )

            # Analyze statistics
            stats = self.statistical_analysis(measurements)

            result = StressTestResult(
                condition_name=config_name,
                statistics=stats,
                measurements=measurements
            )
            results[config_name] = result

        with self._lock:
            self.stress_tests.update(results)

        return results

    def plot_distribution(
        self,
        output_path: Optional[str] = None,
        show_percentiles: bool = True,
        measurements: Optional[List[WCETMeasurement]] = None
    ) -> Optional[str]:
        """
        Generate timing distribution histogram.

        Creates a histogram showing the distribution of execution times with
        optional percentile markers. Requires matplotlib.

        Args:
            output_path: Path to save plot (PNG). If None, generates default name.
            show_percentiles: Whether to show 95th/99th percentile lines
            measurements: Measurements to plot (uses stored measurements if None)

        Returns:
            Path to saved plot, or None if matplotlib unavailable

        Example:
            >>> analyzer.plot_distribution('wcet_histogram.png')
            >>> # Or with default name
            >>> path = analyzer.plot_distribution()
            >>> print(f"Plot saved to: {path}")
        """
        if not MATPLOTLIB_AVAILABLE:
            print("[WCET] Warning: matplotlib not available, cannot generate plot")
            return None

        if measurements is None:
            with self._lock:
                measurements = self.measurements.copy()

        if not measurements:
            print("[WCET] Warning: No measurements to plot")
            return None

        times = [m.execution_time_ms for m in measurements]
        stats = self.statistical_analysis(measurements)

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Histogram
        n, bins, patches = ax.hist(
            times,
            bins=50,
            alpha=0.7,
            color='steelblue',
            edgecolor='black'
        )

        # Add percentile lines if requested
        if show_percentiles:
            ax.axvline(stats.p95_ms, color='orange', linestyle='--',
                      linewidth=2, label=f'95th %ile: {stats.p95_ms:.3f} ms')
            ax.axvline(stats.p99_ms, color='red', linestyle='--',
                      linewidth=2, label=f'99th %ile: {stats.p99_ms:.3f} ms')
            ax.axvline(stats.mean_ms, color='green', linestyle='-',
                      linewidth=2, label=f'Mean: {stats.mean_ms:.3f} ms')

        # Labels and title
        ax.set_xlabel('Execution Time (ms)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'WCET Distribution - {self.name}\n(n={len(times)} samples)',
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # Save figure
        if output_path is None:
            output_path = f"wcet_distribution_{int(time.time())}.png"

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[WCET] Plot saved to: {output_path}")
        return output_path

    def generate_report(self) -> str:
        """
        Generate comprehensive WCET analysis report.

        Creates a detailed text report including:
        - Statistical summary
        - Confidence intervals
        - Recommended safe task period
        - Stress test results (if available)

        Returns:
            Report as formatted string

        Example:
            >>> report = analyzer.generate_report()
            >>> print(report)
            >>> # Or save to file
            >>> with open('wcet_report.txt', 'w') as f:
            ...     f.write(report)
        """
        if not self.measurements:
            return "No measurements available for report generation."

        stats = self.statistical_analysis()

        lines = []
        lines.append("=" * 70)
        lines.append(f"WCET ANALYSIS REPORT: {self.name}")
        lines.append("=" * 70)
        lines.append("")

        # Statistical Summary
        lines.append("STATISTICAL SUMMARY")
        lines.append("-" * 70)
        lines.append(f"Sample Size:        {stats.sample_size:,} measurements")
        lines.append(f"Minimum:            {stats.min_ms:.6f} ms")
        lines.append(f"Maximum (WCET):     {stats.max_ms:.6f} ms")
        lines.append(f"Mean:               {stats.mean_ms:.6f} ms")
        lines.append(f"Median:             {stats.median_ms:.6f} ms")
        lines.append(f"Std Deviation:      {stats.std_dev_ms:.6f} ms")
        lines.append(f"Coefficient of Var: {(stats.std_dev_ms/stats.mean_ms*100):.2f}%")
        lines.append("")

        # Percentiles
        lines.append("PERCENTILES (Recommended WCET Estimates)")
        lines.append("-" * 70)
        lines.append(f"95th Percentile:    {stats.p95_ms:.6f} ms")
        lines.append(f"99th Percentile:    {stats.p99_ms:.6f} ms  <- Conservative estimate")
        lines.append(f"99.9th Percentile:  {stats.p999_ms:.6f} ms  <- Safety-critical")
        lines.append("")

        # Confidence Interval
        lines.append("CONFIDENCE INTERVALS")
        lines.append("-" * 70)
        ci_lower, ci_upper = stats.confidence_interval_95
        lines.append(f"95% CI for Mean:    [{ci_lower:.6f}, {ci_upper:.6f}] ms")
        lines.append("")

        # Recommendations
        lines.append("RECOMMENDATIONS")
        lines.append("-" * 70)
        lines.append(f"Conservative WCET:  {stats.p99_ms:.6f} ms (99th percentile)")
        lines.append(f"Safety-Critical:    {stats.p999_ms:.6f} ms (99.9th percentile)")
        lines.append("")

        # Safe periods for different utilization targets
        for util_target in [0.5, 0.7, 0.8]:
            safe_period = stats.p99_ms / util_target
            lines.append(f"Safe Period ({int(util_target*100)}% util): >= {safe_period:.3f} ms "
                        f"({1000/safe_period:.1f} Hz)")
        lines.append("")

        # Stress Test Results
        if self.stress_tests:
            lines.append("STRESS TEST RESULTS")
            lines.append("-" * 70)
            for test_name, result in self.stress_tests.items():
                lines.append(f"\nCondition: {test_name}")
                lines.append(f"  Mean:    {result.statistics.mean_ms:.6f} ms")
                lines.append(f"  P99:     {result.statistics.p99_ms:.6f} ms")
                lines.append(f"  Max:     {result.statistics.max_ms:.6f} ms")
                lines.append(f"  Samples: {result.statistics.sample_size}")
            lines.append("")

        # Footer
        lines.append("=" * 70)
        lines.append(f"Report generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 70)

        report = "\n".join(lines)
        return report

    def export_json(self, filepath: str):
        """
        Export all measurements and statistics to JSON.

        Args:
            filepath: Path to output JSON file

        Example:
            >>> analyzer.export_json('wcet_results.json')
        """
        data = {
            'name': self.name,
            'timestamp': time.time(),
            'statistics': asdict(self._statistics) if self._statistics else None,
            'measurements': [asdict(m) for m in self.measurements],
            'stress_tests': {
                name: {
                    'condition_name': result.condition_name,
                    'statistics': asdict(result.statistics),
                    'measurement_count': len(result.measurements)
                }
                for name, result in self.stress_tests.items()
            }
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"[WCET] Exported to JSON: {filepath}")

    def export_csv(self, filepath: str):
        """
        Export measurements to CSV file.

        Args:
            filepath: Path to output CSV file

        Example:
            >>> analyzer.export_csv('wcet_measurements.csv')
        """
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                'iteration',
                'execution_time_ms',
                'timestamp',
                'cpu_load',
                'input_complexity'
            ])

            # Data rows
            for m in self.measurements:
                writer.writerow([
                    m.iteration,
                    m.execution_time_ms,
                    m.timestamp,
                    m.cpu_load if m.cpu_load is not None else '',
                    m.input_complexity if m.input_complexity else ''
                ])

        print(f"[WCET] Exported to CSV: {filepath}")

    def compare_stress_tests(self) -> str:
        """
        Generate comparison report for all stress tests.

        Returns:
            Formatted comparison table

        Example:
            >>> # After running stress tests
            >>> comparison = analyzer.compare_stress_tests()
            >>> print(comparison)
        """
        if not self.stress_tests:
            return "No stress test results available."

        lines = []
        lines.append("\nSTRESS TEST COMPARISON")
        lines.append("=" * 90)
        lines.append(f"{'Condition':<25} {'Mean':<12} {'P95':<12} {'P99':<12} {'Max':<12} {'Samples':<8}")
        lines.append("-" * 90)

        for name, result in sorted(self.stress_tests.items()):
            s = result.statistics
            lines.append(
                f"{name:<25} "
                f"{s.mean_ms:<12.6f} "
                f"{s.p95_ms:<12.6f} "
                f"{s.p99_ms:<12.6f} "
                f"{s.max_ms:<12.6f} "
                f"{s.sample_size:<8}"
            )

        lines.append("=" * 90)

        return "\n".join(lines)


def example_usage():
    """
    Example demonstrating WCET analyzer usage.

    Run with: python -m src.scheduler.wcet_analyzer
    """
    import random

    print("\n" + "=" * 70)
    print("WCET ANALYZER - EXAMPLE USAGE")
    print("=" * 70)

    # Define a synthetic task that simulates vision processing
    def vision_task(num_obstacles=10, processing_time_base=0.001):
        """Simulated vision processing task."""
        # Simulate variable execution time based on scene complexity
        jitter = random.gauss(0, 0.0001)  # Some timing jitter
        complexity_factor = 1 + (num_obstacles / 100.0)
        time.sleep(processing_time_base * complexity_factor + abs(jitter))
        return [f"obstacle_{i}" for i in range(num_obstacles)]

    # Create analyzer
    analyzer = WCETAnalyzer(name="Vision Task Analysis")

    # 1. Basic WCET measurement
    print("\n[1] Basic WCET Measurement...")
    measurements = analyzer.measure_wcet(
        vision_task,
        iterations=500,
        task_kwargs={'num_obstacles': 10}
    )

    # 2. Statistical analysis
    print("\n[2] Statistical Analysis...")
    stats = analyzer.statistical_analysis()
    print(f"\nResults:")
    print(f"  Mean:   {stats.mean_ms:.3f} ms")
    print(f"  Median: {stats.median_ms:.3f} ms")
    print(f"  Std Dev: {stats.std_dev_ms:.3f} ms")
    print(f"  P95:    {stats.p95_ms:.3f} ms")
    print(f"  P99:    {stats.p99_ms:.3f} ms")

    # 3. Deadline verification
    print("\n[3] Deadline Verification...")
    deadline = 5.0  # 5 ms deadline
    is_safe = analyzer.verify_deadline(
        wcet=stats.p99_ms,
        deadline=deadline,
        safety_margin=0.2
    )

    # 4. Input complexity stress test
    print("\n[4] Input Complexity Stress Test...")
    complexity_configs = {
        'empty_scene': {'num_obstacles': 0},
        'simple_scene': {'num_obstacles': 5},
        'normal_scene': {'num_obstacles': 20},
        'cluttered_scene': {'num_obstacles': 50}
    }

    complexity_results = analyzer.stress_test_input_complexity(
        vision_task,
        complexity_configs,
        iterations_per_config=200
    )

    # 5. Generate comparison
    print(analyzer.compare_stress_tests())

    # 6. Generate full report
    print("\n[5] Generating Full Report...")
    report = analyzer.generate_report()
    print("\n" + report)

    # 7. Export results
    print("\n[6] Exporting Results...")
    analyzer.export_json('/tmp/wcet_results.json')
    analyzer.export_csv('/tmp/wcet_measurements.csv')

    # 8. Generate plot (if matplotlib available)
    if MATPLOTLIB_AVAILABLE:
        print("\n[7] Generating Distribution Plot...")
        plot_path = analyzer.plot_distribution('/tmp/wcet_distribution.png')
        if plot_path:
            print(f"Plot saved to: {plot_path}")

    print("\n" + "=" * 70)
    print("EXAMPLE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    example_usage()
