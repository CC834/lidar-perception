"""Run the complete pipeline without sensor hardware."""

from pathlib import Path

from lidar_perception.visualization import create_demo_figure

if __name__ == "__main__":
    output = Path("docs/images/pipeline-demo.png")
    metrics = create_demo_figure(output)
    print(f"Saved {output}")
    for name, value in metrics.items():
        print(f"{name}: {value}")
