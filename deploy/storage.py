"""Preparación explícita y verificación de la SQLite del contenedor."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile, TemporaryFile

from backend.app.storage.db import inicializar_base
from backend.app.storage.migraciones_simulacion import (
    ErrorPreparacionSimulaciones,
    preparar_esquema_simulaciones,
)


MOUNT = Path("/var/lib/tesis")
DATABASE = MOUNT / "tesis.sqlite3"
TABLES = {
    "conjunto_datos", "serie_temporal", "venta_diaria", "experimento",
    "pronostico", "detalle_pronostico", "evaluacion", "simulacion",
    "perfil_global_conjunto", "version_esquema_simulaciones",
    "ejecucion_simulacion", "escenario_simulacion",
}


def mounted_database() -> Path:
    if os.environ.get("TESIS_DB_PATH") != str(DATABASE):
        raise ValueError(f"TESIS_DB_PATH debe ser exactamente {DATABASE}")
    mount_points = {
        line.split()[4]
        for line in Path("/proc/self/mountinfo").read_text().splitlines()
    }
    if str(MOUNT) not in mount_points or MOUNT.resolve() != MOUNT:
        raise ValueError(f"Falta el montaje dedicado en {MOUNT}")
    if DATABASE.is_symlink():
        raise ValueError("La SQLite no puede ser un enlace simbólico")
    with TemporaryFile(dir=MOUNT):
        pass
    return DATABASE


def verify(database: Path) -> str:
    if not database.is_file() or database.is_symlink():
        raise ValueError("Falta el archivo SQLite preparado")
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
        actual = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' "
                "AND name NOT GLOB 'sqlite_*'"
            )
        }
        if actual != TABLES:
            raise ValueError("Se requieren exactamente las doce tablas esperadas")
        if conn.execute("SELECT id, version FROM version_esquema_simulaciones").fetchall() != [(1, 1)]:
            raise ValueError("La versión del esquema SQLite no coincide")
        if conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Falló la verificación de integridad SQLite")
        if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("SQLite contiene referencias inválidas")
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
    result = preparar_esquema_simulaciones(database)
    if result["estado"] != "verificado" or result["hubo_escritura"]:
        raise ValueError("El esquema existente no pasó la verificación")
    return journal


def prepare(destination: Path, source: Path | None = None) -> None:
    if not destination.is_absolute() or destination.exists() or destination.is_symlink():
        raise ValueError("El destino debe ser una ruta absoluta nueva")
    with NamedTemporaryFile(dir=destination.parent, prefix=".tesis-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        if source is None:
            inicializar_base(temporary)
            preparar_esquema_simulaciones(temporary)
        else:
            with (
                closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as origin,
                closing(sqlite3.connect(temporary)) as target,
            ):
                origin.backup(target)
        verify(temporary)
        # Publicación atómica sin reemplazar una base de otro proceso.
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("init", "verify", "serve"):
        actions.add_parser(action)
    for action in ("backup", "restore"):
        actions.add_parser(action).add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        database = mounted_database()
        if args.action == "init":
            prepare(database)
        if args.action == "restore":
            source = args.file
            if not source.is_absolute() or source.resolve().is_relative_to(MOUNT):
                raise ValueError("El respaldo debe estar en un montaje independiente")
            verify(source)
            prepare(database, source=source)
        if args.action == "backup":
            target = args.file
            if target.resolve().is_relative_to(MOUNT):
                raise ValueError("El respaldo debe escribirse fuera del volumen primario")
            verify(database)
            prepare(target, source=database)
        journal = verify(database)
        print(f"SQLite verificada: 12 tablas, versión 1, journal={journal}")
        if args.action == "serve":
            os.execv(sys.executable, [
                sys.executable, "-m", "uvicorn", "backend.app.main:app",
                "--host", "0.0.0.0", "--port", "8000", "--workers", "1",
                "--forwarded-allow-ips", "*",
            ])
    except (ValueError, OSError, sqlite3.Error, ErrorPreparacionSimulaciones) as error:
        print(f"Almacenamiento no disponible: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
