import click

from fraud_detection.datasets import download_ieeecis
from fraud_detection.splits import split_ieeecis
from fraud_detection.preprocess import preprocess_ieeecis
from fraud_detection.graphs import build_graphs_ieeecis
from fraud_detection.static_training import train_static_ieeecis
from fraud_detection.continual_pyclad import train_continual_pyclad_ieeecis


@click.group()
def cli() -> None:
    """CLI projektu fraud-detection."""
    pass


cli.add_command(download_ieeecis)
cli.add_command(split_ieeecis)
cli.add_command(preprocess_ieeecis)
cli.add_command(build_graphs_ieeecis)
cli.add_command(train_static_ieeecis)
cli.add_command(train_continual_pyclad_ieeecis)



if __name__ == "__main__":
    cli()