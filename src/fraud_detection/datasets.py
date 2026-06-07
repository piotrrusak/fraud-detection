from pathlib import Path
import shutil

import click
import kagglehub


COMPETITION_NAME = "ieee-fraud-detection"


@click.command("download-ieeecis")
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "raw",
    show_default=True,
)
@click.option("--force", is_flag=True, help="Replace existing files.")
def download_ieeecis(output_dir: Path, force: bool) -> None:
    """
    Download files using kagglehub.
    """
    
    expected_files = [
        "train_transaction.csv",
        "train_identity.csv",
        "test_transaction.csv",
        "test_identity.csv",
        "sample_submission.csv",
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    if all((output_dir / filename).exists() for filename in expected_files) and not force:
        click.secho("Dataset already exists.", fg="green")
        click.echo(f"Folder: {output_dir}")
        return

    click.secho("Downloading IEEE-CIS Fraud Detection...", fg="cyan")

    downloaded_path = Path(kagglehub.competition_download(COMPETITION_NAME))

    for source_file in downloaded_path.iterdir():
        if source_file.is_file():
            shutil.copy2(source_file, output_dir / source_file.name)

    missing = [filename for filename in expected_files if not (output_dir / filename).exists()]
    if missing:
        raise click.ClickException(
            "Some files are missing:\n"
            + "\n".join(f"- {filename}" for filename in missing)
        )

    click.secho("Done.", fg="green")
    click.echo(f"Data dir: {output_dir}")

    for filename in expected_files:
        click.echo(f"- {output_dir / filename}")