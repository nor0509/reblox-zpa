import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from src.clients.steam_store_client import SteamStoreClient
from src.clients.steamspy_client import SteamSpyClient
from src.config import get_settings
from src.services.discovery_service import DiscoveryService
from src.services.enrichment_service import EnrichmentService
from src.services.silver_service import SilverTransformService
from src.storage.exporter import ParquetExporter
from src.storage.state_manager import StateManager

# Konfiguracja logowania do strumienia wyjściowego (stdout) dla kontenerów i terminala.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

app = typer.Typer(
    name="steam-pipeline",
    help="Narzędzie do pobierania danych o grach ze Steam i eksportu do plików Parquet.",
    add_completion=False,
)
console = Console()


@app.command()
def discover(
    max_pages: int = typer.Option(
        100, "--max-pages", "-p", help="Maksymalna liczba stron do pobrania ze SteamSpy."
    ),
) -> None:
    """Krok 1: Pobiera listę gier ze SteamSpy i zapisuje postęp w bazie SQLite."""
    settings = get_settings()
    state_manager = StateManager(settings.sqlite_db_path)
    with SteamSpyClient(settings) as client:
        service = DiscoveryService(state_manager, client, settings)
        saved = service.fetch_catalog(max_pages=max_pages)
        console.print(
            f"[bold green]Zakończono pobieranie katalogu. Zapisano gier: {saved}[/bold green]"
        )


@app.command(name="filter")
def filter_games() -> None:
    """Krok 2: Odrzuca gry, które mają zbyt mało recenzji."""
    settings = get_settings()
    state_manager = StateManager(settings.sqlite_db_path)
    with SteamSpyClient(settings) as client:
        service = DiscoveryService(state_manager, client, settings)
        result = service.filter_by_review_volume()
        console.print(
            f"[bold cyan]Wynik filtrowania:[/bold cyan] Zakwalifikowano: {result['qualified']} | Odrzucono: {result['skipped']}"
        )


@app.command()
def enrich(
    batch_size: int = typer.Option(
        100, "--batch-size", "-b", help="Liczba gier pobieranych naraz w jednej paczce."
    ),
    max_games: int | None = typer.Option(
        None, "--max-games", "-m", help="Limit gier do przetworzenia w tym uruchomieniu."
    ),
) -> None:
    """Krok 3: Pobiera szczegółowe informacje o grach z oficjalnego sklepu Steam."""
    settings = get_settings()
    state_manager = StateManager(settings.sqlite_db_path)
    with SteamStoreClient(settings) as client:
        service = EnrichmentService(state_manager, client, settings)
        stats = service.process_enrichment_queue(batch_size=batch_size, max_total_games=max_games)
        console.print(
            f"[bold green]Zakończono pobieranie szczegółów:[/bold green] Sukces: {stats['completed']} | "
            f"Brak w sklepie: {stats['not_found']} | Błędy: {stats['failed']}"
        )


@app.command()
def export() -> None:
    """Krok 4: Eksportuje dane z bazy SQLite do gotowego pliku Parquet."""
    settings = get_settings()
    exporter = ParquetExporter(
        sqlite_db_path=settings.sqlite_db_path,
        processed_dir=settings.processed_data_dir,
    )
    stats = exporter.export_to_parquet()
    console.print(
        f"[bold green]Wygenerowano plik w {settings.processed_data_dir}:[/bold green] "
        f"games.parquet ({stats['games']} wierszy)"
    )


@app.command()
def status() -> None:
    """Pokazuje aktualny stan przetwarzania gier zapisany w bazie SQLite."""
    settings = get_settings()
    state_manager = StateManager(settings.sqlite_db_path)
    summary = state_manager.get_status_summary()
    last_page = state_manager.get_last_fetched_steamspy_page()

    table = Table(title=f"Stan bazy (Ostatnia pobrana strona SteamSpy: {last_page})")
    table.add_column("Status", style="cyan", no_wrap=True)
    table.add_column("Liczba Gier", justify="right", style="magenta")

    for state_name, count in sorted(summary.items()):
        table.add_row(state_name, str(count))

    console.print(table)


@app.command()
def transform(
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Ścieżka do pliku źródłowego games.parquet."),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Ścieżka docelowa dla pliku games_silver.parquet."),
    ] = None,
) -> None:
    """Krok 5: Czyści dane i generuje warstwę Silver (games_silver.parquet)."""
    settings = get_settings()
    src_path = input_file or (settings.processed_data_dir / "games.parquet")
    dst_path = output_file or (settings.processed_data_dir / "games_silver.parquet")

    service = SilverTransformService(input_parquet=src_path, output_parquet=dst_path)
    try:
        stats = service.build_silver()
    except FileNotFoundError as exc:
        console.print(f"[bold red]Błąd:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Wygenerowano warstwę Silver ({dst_path}):[/bold green] "
        f"{stats['rows']} wierszy, {stats['columns']} kolumn"
    )


@app.command()
def preprocess(
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Ścieżka do pliku games_silver.parquet."),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Ścieżka docelowa dla features_ml.parquet."),
    ] = None,
    top_n: int = typer.Option(10, "--top-n", min=1, help="Liczba najczęstszych etykiet listowych."),
) -> None:
    """Krok 6: Buduje cechy ML z podziałem train/test bez data leakage."""
    from src.preprocessing import build_features

    settings = get_settings()
    src_path = input_file or (settings.processed_data_dir / "games_silver.parquet")
    dst_path = output_file or (settings.processed_data_dir / "features_ml.parquet")
    try:
        stats = build_features(src_path, dst_path, top_n=top_n)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Błąd:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[bold green]Wygenerowano cechy ML ({dst_path}):[/bold green] "
        f"{stats['rows']} wierszy, train: {stats['train_rows']}, test: {stats['test_rows']}"
    )


@app.command(name="model")
def model(
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Ścieżka do pliku features_ml.parquet."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Katalog na wyniki modeli i raporty."),
    ] = None,
    top_n: int = typer.Option(10, "--top-n", min=1, help="Liczba gatunków/kategorii kodowanych osobno."),
    min_cluster_size: int = typer.Option(
        50,
        "--min-cluster-size",
        min=2,
        help="Minimalny rozmiar klastra HDBSCAN.",
    ),
    tuning_trials: int = typer.Option(
        20,
        "--tuning-trials",
        min=1,
        help="Liczba prób Optuny dla każdego modelu LightGBM.",
    ),
) -> None:
    """Krok 7: Grupuje gry, optymalizuje modele i trenuje je bez leakage."""
    from src.modeling import run_modeling

    settings = get_settings()
    src_path = input_file or (settings.processed_data_dir / "features_ml.parquet")
    dst_path = output_dir or (Path("reports") / "modeling")
    try:
        stats = run_modeling(
            src_path,
            dst_path,
            top_n=top_n,
            min_cluster_size=min_cluster_size,
            tuning_trials=tuning_trials,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Błąd:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[bold green]Modelowanie zakończone:[/bold green] {stats['rows']} gier, "
        f"{stats['clusters']} klastrów. Raport: {stats['metrics_file']}"
    )


@app.command(name="run-all")
def run_all(
    max_pages: int = typer.Option(
        100, "--max-pages", "-p", help="Maksymalna liczba stron do pobrania ze SteamSpy."
    ),
    max_games: int | None = typer.Option(
        None, "--max-games", "-m", help="Limit gier do przetworzenia w sklepie Steam."
    ),
) -> None:
    """Uruchamia pełny proces po kolei: Pobieranie -> Filtrowanie -> Szczegóły -> Eksport -> Silver."""
    discover(max_pages=max_pages)
    filter_games()
    enrich(batch_size=100, max_games=max_games)
    export()
    transform()


if __name__ == "__main__":
    app()
