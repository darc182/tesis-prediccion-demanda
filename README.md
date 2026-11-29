# Predicción de demanda y análisis de reposición de inventario

**Trabajo de Integración Curricular — Tecnología Superior en Desarrollo de Software · ESFOT / Escuela Politécnica Nacional**

Aplicación web académica para explorar ventas históricas, generar pronósticos de demanda, comparar su precisión y simular escenarios de reposición mediante datos públicos de **Corporación Favorita (Ecuador)**.

> **¿Es la primera vez que abre este proyecto?** Empiece por [«Instalación paso a paso»](#3-instalación-paso-a-paso-en-windows) y después siga [«Primera demostración guiada»](#6-primera-demostración-guiada). No es necesario conocer aprendizaje automático para realizar el recorrido básico.

> **Importante:** este repositorio contiene el **código fuente**, no una aplicación publicada en Internet ni un ejecutable para abrir con doble clic. Para usarla en su computadora es necesario iniciar dos servicios locales: FastAPI (backend) y React/Vite (frontend).

## 1. ¿Qué hace este proyecto?

El sistema permite estudiar un caso concreto: **¿cuánto podría vender una tienda de una determinada familia de productos durante los próximos 15 días?**

El recorrido general es:

```text
Archivo de ventas (train.csv)
       ↓
1. Datos: cargar y validar el archivo
       ↓
2. Histórico: elegir tienda y familia; explorar las ventas
       ↓
3. Pronósticos: generar estimaciones para 15 días
       ↓
4. Comparación: comparar las estimaciones con ventas reales
       ↓
5. Simulación: registrar y consultar escenarios hipotéticos de reposición
```

**Ejemplo:** seleccionar la **tienda 8** y la familia **BREAD/BAKERY** (panadería), generar pronósticos y verificar cuál presentó menor error en los períodos de validación.

La aplicación es un **prototipo académico**. No está conectada a los sistemas internos de Corporación Favorita, no maneja inventarios reales de esa empresa y no genera órdenes de compra.

### Tecnologías utilizadas

| Parte | Tecnología | Para qué se utiliza |
|---|---|---|
| Interfaz | React, TypeScript y Vite | Pantallas, formularios, gráficos y tablas |
| Servidor | Python y FastAPI | Validación, consultas, experimentos, evaluación y simulación |
| Almacenamiento | SQLite | Series seleccionadas, experimentos, pronósticos y simulaciones registradas |
| Procesamiento y modelos | pandas, NumPy y scikit-learn | Preparación de datos y predicción |
| Método de trabajo | CRISP-DM y desarrollo iterativo | Organización del análisis y la implementación |

## 2. Antes de empezar

Esta guía está escrita para **Windows 10/11 con PowerShell**. Los comandos se ejecutan en su computadora, no en la página web de GitHub.

Necesita instalar:

1. **Python 3.12** (el entorno de desarrollo del proyecto utiliza Python 3.12.5).
2. **Node.js compatible con Vite 8**, por ejemplo Node.js 22.12 o posterior de la rama 22.
3. **Git**, si desea descargar el proyecto mediante `git clone`. También puede descargar un ZIP desde GitHub.
4. Conexión a Internet para descargar dependencias y el conjunto de datos la primera vez.

Puede verificar las instalaciones abriendo PowerShell y escribiendo:

```powershell
py -3.12 --version
node --version
npm --version
git --version
```

Si un comando indica que no se reconoce, instale esa herramienta antes de continuar. Si descargó el código como ZIP, no necesita Git para ejecutar la aplicación.

**El archivo `train.csv` NO viene incluido en el repositorio.** Descárguelo desde el conjunto de datos público de Kaggle:

**[Store Sales – Time Series Forecasting (Kaggle): archivos de datos](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)**

Es posible que Kaggle solicite iniciar sesión o aceptar las condiciones del conjunto. Necesita específicamente **`train.csv`**. No use `test.csv` ni `sample_submission.csv` para el recorrido descrito aquí.

## 3. Instalación paso a paso en Windows

> Realice esta sección **una sola vez** por computadora o después de una instalación nueva. Prepare la base SQLite antes de cargar datos.

### Paso 1 — Descargar el proyecto

En PowerShell:

```powershell
git clone https://github.com/darc182/tesis-prediccion-demanda.git
cd tesis-prediccion-demanda
```

**Alternativa sin Git:** en la página del repositorio pulse **Code → Download ZIP**, descomprima la carpeta y ábrala. En el Explorador de Windows, entre en esa carpeta, escriba `powershell` en la barra de dirección y presione **Enter**.

A partir de aquí, todos los comandos indicados para la raíz del proyecto deben ejecutarse desde la carpeta que contiene `backend`, `frontend` y `requirements.txt`.

### Paso 2 — Crear el entorno de Python

```powershell
py -3.12 -m venv .venv
```

El comando crea la carpeta `.venv`, donde se instalarán las bibliotecas del proyecto. **No necesita activar manualmente el entorno virtual**: los comandos siguientes usan directamente su Python.

### Paso 3 — Instalar las bibliotecas de Python

Ejecute los **tres comandos**, uno detrás de otro:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-modelado.txt
```

¿Por qué son tres? Porque el repositorio separa las dependencias generales, las del servidor FastAPI y las del modelado con scikit-learn. Instalar solamente el primer archivo puede dejar funciones sin sus bibliotecas.

Espere a que **cada instalación termine sin errores** antes de ejecutar la siguiente.

### Paso 4 — Instalar la interfaz web

Desde la raíz del proyecto:

```powershell
cd frontend
npm ci
cd ..
```

`npm ci` utiliza el archivo de versiones del proyecto para instalar las dependencias de React/Vite. La carpeta `node_modules` se genera en su computadora.

### Paso 5 — Preparar la base de datos local

En una instalación nueva, ejecute estos comandos **una sola vez**, desde la raíz del proyecto. Puede omitir este paso si ya dispone de una base compatible y preparada para Simulación.

```powershell
$rutaBase = Join-Path $PWD.Path 'data\local\tesis.sqlite3'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $rutaBase) | Out-Null

if (Test-Path -LiteralPath $rutaBase) {
    Write-Host 'La base ya existe. No se ha modificado.'
} else {
    .\.venv\Scripts\python.exe -c "import sys; from backend.app.storage.db import inicializar_base; from backend.app.storage.migraciones_simulacion import preparar_esquema_simulaciones; ruta = sys.argv[1]; inicializar_base(ruta); print(preparar_esquema_simulaciones(ruta))" $rutaBase
    if ($LASTEXITCODE -ne 0) { throw 'La preparación no terminó. Revise el error antes de continuar.' }
}
```

`inicializar_base(ruta)` crea las **nueve tablas iniciales**. A continuación, `preparar_esquema_simulaciones(ruta_base)` de `backend/app/storage/migraciones_simulacion.py` añade **tres tablas**: `version_esquema_simulaciones`, `ejecucion_simulacion` y `escenario_simulacion`. En una base nueva preparada correctamente, el resultado indica `estado: preparado`. Las ventas se importan desde la pestaña **Datos**.

Para usar otra base compatible, conserve su archivo y seleccione su ruta en el arranque de FastAPI. Si una base existente da errores de esquema, consulte la sección 8 antes de aplicar cambios.

### Paso 6 — Preparar el CSV original

Después de descargar y descomprimir los archivos de Kaggle, coloque `train.csv` en:

```text
tesis-prediccion-demanda/
└── data/
    ├── local/
    │   └── tesis.sqlite3
    └── raw/
        └── train.csv
```

Si no existe `data/raw`, créela desde la raíz del proyecto:

```powershell
New-Item -ItemType Directory -Force -Path .\data\raw | Out-Null
```

El archivo CSV también puede seleccionarse desde otra carpeta cuando utilice el formulario de carga. Guardarlo en `data/raw` solo ayuda a mantener el proyecto organizado.

**No suba `train.csv` ni `tesis.sqlite3` a GitHub.** Ambos están excluidos por `.gitignore`.

## 4. Encender la aplicación (cada vez que quiera usarla)

Necesita **dos ventanas de PowerShell abiertas al mismo tiempo**.

### Ventana 1 — Iniciar FastAPI (servidor)

Abra PowerShell **en la raíz del proyecto** y ejecute:

```powershell
$env:TESIS_DB_PATH = (Resolve-Path .\data\local\tesis.sqlite3 -ErrorAction Stop).Path
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Mantenga esta ventana abierta. Si usa una base existente en otra ubicación, sustituya la ruta en `Resolve-Path` por la de ese archivo. Defina `TESIS_DB_PATH` **en la misma ventana donde inicia FastAPI**. Vite envía las solicitudes de la aplicación a `127.0.0.1:8000`.

**Comprobación rápida:** abra esta dirección en su navegador:

**http://127.0.0.1:8000/health**

Debe aparecer:

```json
{"status":"ok"}
```

Si aparece esa respuesta, FastAPI está funcionando.

### Ventana 2 — Iniciar React (interfaz)

Abra **otra** ventana de PowerShell en la raíz del proyecto:

```powershell
cd frontend
npm run dev
```

La terminal mostrará una dirección local, normalmente **http://localhost:5173/**. Ábrala en el navegador.

**«FastAPI conectado»** confirma la comunicación con el servidor. En **Datos** puede comprobar si también hay un conjunto activo con series disponibles.

| Dirección | Para qué sirve |
|---|---|
| Dirección local indicada por Vite | Aplicación web |
| http://127.0.0.1:8000/health | Comprueba que el servidor responde |
| http://127.0.0.1:8000/docs | Documentación técnica interactiva de la API (opcional) |

**Atención:** `localhost` es su propia computadora. Esta dirección no permite entrar a la aplicación desde otro equipo por Internet.

### Para cerrar la aplicación

En **cada una** de las dos terminales presione `Ctrl + C`. Esto detiene los servidores; **no elimina la base ni los resultados guardados**.

Para volver a usar la aplicación, repita la sección 4 con la misma base. Las series, los pronósticos y las simulaciones guardadas siguen disponibles. Cargue un CSV si necesita activar un conjunto distinto.

## 5. ¿Qué significa cada pestaña?

| Pestaña | Pregunta que ayuda a responder | Qué debe hacer el usuario |
|---|---|---|
| **Datos** | ¿Qué contiene el archivo de ventas? | Revisar el conjunto activo, cargar un CSV cuando haga falta y consultar el panorama global |
| **Histórico** | ¿Cómo se ha vendido esta familia de productos en esta tienda? | Elegir tienda y familia, consultar el histórico y revisar el gráfico, la tabla o el perfil de la serie |
| **Pronósticos** | ¿Cuánto se estima vender durante los siguientes 15 días? | Generar un pronóstico individual o lanzar la batería para un corte y consultar pronósticos guardados |
| **Comparación** | ¿Qué pronóstico estuvo más cerca de las ventas reales? | Evaluar pronósticos por corte o consolidar tres cortes. Revisar MAE, WAPE, RMSE y cobertura |
| **Simulación** | ¿Cómo cambiaría la reposición con distintas condiciones de inventario? | Seleccionar un pronóstico, registrar escenarios hipotéticos y consultar el historial |

> Las opciones de análisis, parámetros y comparaciones avanzadas son **opcionales** para realizar la primera demostración. No hace falta dominarlas todas para verificar que el flujo básico funciona.

## 6. Primera demostración guiada

**Objetivo:** completar un recorrido sencillo con un ejemplo real: tienda **8**, familia **BREAD/BAKERY**. No es necesario escribir SQL ni modificar código.

### A — Preparar el conjunto activo (Datos)

1. Abra la dirección que muestra Vite y entre en **Datos**.
2. Si ya hay un conjunto activo con las series disponibles, puede pasar a **Histórico**. En una base vacía o si quiere cambiar de conjunto, elija `train.csv` en **Archivo CSV** y pulse **Validar y cargar conjunto de datos**. Consulte la ayuda de formato del formulario si necesita comprobar las columnas.
3. Espere a **«Datos cargados correctamente»** y a la confirmación de que las series están disponibles. La carga de un archivo grande puede tardar varios minutos.
4. Use **Consultar panorama global** para ver el resumen almacenado del archivo completo. Si el conjunto proviene de una carga anterior y el panorama no está disponible, puede continuar con las series activas.

Una carga satisfactoria activa el nuevo conjunto para las consultas. Los conjuntos anteriores se conservan en SQLite. De un archivo completo se importan las observaciones de las combinaciones habilitadas que estén presentes, hasta las **diez series tienda–familia** de `config/series_seleccionadas.json`. Las funciones de exploración, pronóstico y simulación trabajan con esas series. El SHA-256 identifica el contenido del archivo de origen y el ID identifica el conjunto en la aplicación.

### B — Explorar las ventas (Histórico)

1. Entre en **Histórico**.
2. En el selector de tienda, elija **8**.
3. En familia, elija **BREAD/BAKERY**.
4. Pulse **Consultar histórico** y revise el gráfico y la tabla de ventas diarias. Puede dejar las fechas vacías para consultar todo lo disponible.
5. Para explorar estadísticas hasta una fecha de corte permitida, utilice **Analizar serie**.

**Importante:** una venta igual a `0` significa que existe un registro con venta cero. Una fecha **sin registro** significa que no hay una observación registrada para ese día. La aplicación no debe confundirlos.

### C — Generar predicciones (Pronósticos)

1. Entre en **Pronósticos** y conserve la misma tienda y familia.
2. Seleccione el corte **2017-06-16**.
3. Para la primera demostración, use **«Ejecutar batería de cinco configuraciones»** en lugar de editar manualmente los parámetros avanzados.
4. Revise el resumen de ejecución. La batería intenta producir una línea base y cuatro configuraciones de modelos; cada elemento informa si fue creado, reutilizado, falló o no se ejecutó.
5. En el historial, pulse **Ver pronóstico** para revisar el gráfico y la tabla de 15 días, o **Ver configuración** para distinguir ejecuciones por su técnica, fecha y parámetros efectivos.

Para generar un pronóstico individual, elija la técnica y pulse **Generar pronóstico**. Puede empezar con los valores predeterminados. La fecha de corte indica hasta qué día se puede usar información de entrenamiento. El formulario muestra las fechas inicial y final del pronóstico. La comparación visual del historial superpone estimaciones. Para medir su error frente a ventas observadas, utilice la pestaña **Comparación**.

La batería **no adivina automáticamente el mejor modelo**. Solo genera un conjunto acotado de alternativas para poder evaluarlas después. Si algún elemento falla, consulte su estado: no dé por hecho que se generaron los cinco.

### D — Comparar resultados (Comparación)

1. Abra **Comparación**.
2. Seleccione la misma tienda **8** y familia **BREAD/BAKERY**.
3. Mantenga la modalidad **«Por corte — 15 días»**.
4. Elija el corte **2017-06-16**.
5. Seleccione **dos o tres pronósticos distintos** de ese mismo corte y serie. Identifíquelos por técnica y fecha de generación. Consulte **Ver configuración** si necesita distinguir alternativas de una misma técnica.
6. Pulse **«Comparar evaluaciones»**.
7. Mire primero **WAPE** y **MAE**: en los mismos días evaluados, valores menores indican menor error.

La comparación por corte basta para esta parte de la demostración. La sección 7 describe cómo repetir la evaluación en tres períodos.

### E — Interpretar los errores sin complicaciones

| Indicador | Explicación sencilla |
|---|---|
| **MAE** | Error absoluto promedio entre la venta pronosticada y la real |
| **WAPE** | Error absoluto acumulado como porcentaje del total de ventas observadas. Si ese total es cero, WAPE no está definido |
| **RMSE** | Medida de error que penaliza más los fallos grandes |
| **Cobertura 15/15** | Se encontraron ventas reales para las 15 fechas evaluadas |
| **Cobertura parcial** | Faltan registros reales de uno o más días; no deben inventarse ventas cero |

**Ejemplo:** si un modelo tiene un WAPE de `9 %` y otro `12 %` sobre las **mismas observaciones**, el primero presenta menor error porcentual acumulado. No significa que tenga una «exactitud del 91 %» garantizada.

### F — Registrar y consultar simulaciones (Simulación)

1. Pulse **Simular con este pronóstico** desde el historial de **Pronósticos** o desde el resultado de **Comparación por corte**. También puede abrir **Simulación**, elegir tienda y familia y seleccionar un pronóstico de validación guardado. Revise su técnica, corte y fechas objetivo antes de continuar.
2. Use **Individual A** para un escenario o **Comparación A/B** para contrastar dos. Active **Incluir escenario C** si quiere comparar tres. Todos usan el mismo pronóstico y período de 15 días con condiciones de inventario que puede variar.
3. Complete cada escenario. El **inventario hipotético inicial** es la cantidad disponible al inicio. El **plazo de abastecimiento** es un entero de 0 a 15 días naturales completos. Si corresponde una reposición, se recibe al inicio del día siguiente a la espera. Con plazo 0 llega el día 1 y con plazo 15 queda fuera del horizonte. La **reserva** es un objetivo al final del período si la reposición llega a tiempo, sin garantía de un mínimo diario.
4. Pulse **Registrar simulación**. Revise la cantidad de reposición hipotética, si la recepción cae dentro del horizonte y los días con demanda pendiente. Si la aplicación informa que no pudo confirmar el registro, use **Reintentar la misma solicitud** para conservar la intención original.
5. Use **Consultar detalle registrado** o abra la ejecución desde el **Historial de simulaciones**. Puede **Aplicar filtros** por pronóstico, conjunto, serie o modalidad para encontrar ejecuciones previas.

El formulario ofrece un ejemplo ilustrativo bajo **Ver ejemplo y formato de los valores**. La simulación usa ventas pronosticadas y cantidades hipotéticas de inventario. Sus resultados sirven para estudiar escenarios y no generan órdenes de compra ni describen existencias observadas.

## 7. Comparación avanzada: ¿qué son los tres cortes y las 45 observaciones?

Esta modalidad **no es necesaria para empezar**. Está destinada a quien quiera evaluar la misma configuración predictiva en varios períodos.

| Fecha de corte | Días cuyas ventas se predicen | Máximo de observaciones reales |
|---|---|---:|
| **2017-06-16** | 17 de junio al 1 de julio de 2017 | 15 |
| **2017-07-01** | 2 al 16 de julio de 2017 | 15 |
| **2017-07-16** | 17 al 31 de julio de 2017 | 15 |
| **Total** | Tres períodos consecutivos | **45** |

**¿De dónde sale 45?** De `15 + 15 + 15`. Son **hasta 45 ventas diarias reales de una misma tienda y familia, por configuración evaluada**. No son 45 tiendas ni 45 modelos. Si faltan registros, la cobertura será inferior a 45/45.

**¿Qué diferencia hay entre las dos modalidades?**

- **Por corte:** compara pronósticos correspondientes a **un período de 15 días**.
- **Consolidada:** reúne los errores de **tres períodos de 15 días** para evaluar el desempeño a lo largo de más fechas.

**Para utilizar Consolidada:**

1. En **Pronósticos**, asegúrese de que cada configuración que quiera comparar tenga un pronóstico guardado para cada corte. Puede ejecutar la batería en los tres cortes para obtener alternativas equivalentes.
2. En **Comparación**, seleccione **Consolidada — tres cortes / hasta 45 observaciones**. Pulse **Buscar configuraciones para comparar** y revise qué períodos tiene disponibles cada configuración.
3. Seleccione **dos o tres configuraciones completas**. Si un período tiene varios candidatos, elija el pronóstico guardado por fecha de generación, experimento e identificador.
4. Pulse **Preparar pronósticos** y, luego de revisar la selección, **Consultar consolidación**. Compare las métricas sobre la cobertura indicada. Consulte los resultados por corte y el detalle diario si necesita más información.

Si falta un período, vuelva a **Pronósticos** y genere el pronóstico con la **misma configuración** para el corte indicado. Dos ejecuciones de una misma técnica pueden tener parámetros diferentes. La disponibilidad de tres períodos permite preparar el grupo, y el servidor comprueba la compatibilidad definitiva al consultar. Si el servidor rechaza versiones incompatibles, use **Editar selección rechazada** y pruebe otro candidato del mismo período conservando las demás elecciones. **Selección manual avanzada** queda disponible para inspección y elección directa.

La consolidación usa pronósticos guardados y ventas observadas. WAPE se calcula respecto del total de ventas observadas de los períodos evaluados. La decisión sobre qué configuración conviene estudiar sigue a cargo del usuario.

## 8. Problemas frecuentes y cómo resolverlos

| Lo que aparece | Qué revisar o hacer |
|---|---|
| **«No se pudo conectar con FastAPI»** | Compruebe que la **Ventana 1** siga abierta y que `http://127.0.0.1:8000/health` muestre `{"status":"ok"}`. |
| **La página `localhost:5173` no abre** | Compruebe que ejecutó `npm run dev` dentro de `frontend` y abra **la dirección exacta que muestra Vite**. Si el puerto 5173 está ocupado, Vite puede elegir otro. |
| **`npm` o `node` no se reconoce** | Instale Node.js, cierre y vuelva a abrir PowerShell. |
| **`py -3.12` no se reconoce** | Instale Python 3.12 con su lanzador para Windows o compruebe qué intérprete tiene disponible. |
| **`No module named fastapi` / `sklearn`** | No se instalaron todas las bibliotecas en `.venv`: repita los tres comandos del **Paso 3** utilizando el Python del entorno. |
| **HTTP 503: SQLite no disponible o esquema incompleto** | Compruebe que la ruta configurada en `TESIS_DB_PATH` exista, que FastAPI la reciba en su terminal y que la base tenga el esquema requerido. Consulte el diagnóstico de solo lectura antes de intervenir. |
| **Panorama global no disponible para este conjunto** | La aplicación informa que el resumen del archivo completo no está almacenado. Puede seguir trabajando con las series del conjunto activo. Si el mensaje indica un problema de conexión o respuesta, use la acción de recuperación que muestra la pantalla. |
| **Carga rechazada** | Use el `train.csv` original, compruebe que no esté comprimido y que conserve las columnas obligatorias: `date`, `store_nbr`, `family`, `sales` y `onpromotion`. |
| **No aparecen tiendas o familias** | Verifique que haya un conjunto activo y que la lista de series se haya confirmado. Si la base está vacía, cargue un CSV válido. Solo se ofrecen las combinaciones habilitadas que estén presentes en el archivo. |
| **No aparecen pronósticos para comparar** | Genere primero pronósticos en la pestaña **Pronósticos**, para la misma tienda, familia y fecha de corte. |
| **Consolidada muestra grupos incompletos** | Hace falta un pronóstico elegible por cada uno de los tres cortes en cada grupo. |
| **Simulación muestra un error de esquema (HTTP 409)** | Si la base está incompleta, es incompatible o usa una versión de esquema no admitida, revise su preparación según el paso 5 y el diagnóstico de esta sección. Para una base antigua, respalde el archivo y revise una copia antes de aplicar cambios. |

### Diagnóstico de una base existente

Confirme primero qué ruta usa FastAPI. Si necesita listar las tablas, abra otra ventana de PowerShell desde la raíz del proyecto y use la misma ruta configurada en el servidor. El siguiente ejemplo usa la ubicación habitual y abre SQLite en modo de **solo lectura**.

```powershell
$rutaBase = (Resolve-Path .\data\local\tesis.sqlite3 -ErrorAction Stop).Path
.\.venv\Scripts\python.exe -c "import sqlite3, sys; from pathlib import Path; c = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + '?mode=ro', uri=True); print('Tablas:', ', '.join(f[1] for f in c.execute('PRAGMA table_list') if f[2] == 'table' and not f[1].startswith('sqlite_'))); c.close()" $rutaBase
```

Una base nueva preparada tiene las nueve tablas iniciales y las tres de Simulación indicadas en el paso 5. La lista por sí sola no certifica la compatibilidad de una base antigua. Si aparecen errores de esquema, conserve el archivo, haga un respaldo antes de cualquier intervención y solicite una revisión técnica de la copia. Para una demostración independiente puede usar el paso 5 con una ruta nueva. Esa base comienza vacía y tendrá su propio conjunto activo y sus propios resultados.

## 9. Estructura del proyecto

```text
tesis-prediccion-demanda/
├── backend/
│   ├── app/
│   │   ├── api/                 # Endpoints FastAPI
│   │   ├── services/            # Reglas de negocio, análisis y evaluación
│   │   ├── storage/             # SQLite, esquema y preparación de tablas
│   │   └── main.py              # Inicio de FastAPI
│   └── requirements.txt         # Dependencias del servidor
├── frontend/
│   ├── src/                     # Componentes React y estilos
│   ├── package.json
│   └── package-lock.json
├── scripts/                     # Procesamiento, variables y modelos
├── config/
│   └── series_seleccionadas.json
├── tests/                       # Pruebas automatizadas
├── data/                        # Archivos locales: pueden no existir al clonar
│   ├── raw/                     # train.csv (no incluido en Git)
│   └── local/                   # tesis.sqlite3 (no incluida en Git)
├── requirements.txt             # Dependencias generales de Python
└── requirements-modelado.txt    # Dependencias del modelado
```

## 10. Alcance y estado actual

**Estado final del desarrollo:** las cinco pestañas están disponibles, incluida Simulación. QA-Final se cerró con pruebas sintéticas, aceptación humana del autor y revisión independiente de las evidencias.

| Funcionalidad | Estado en la interfaz actual |
|---|---|
| Carga, validación CSV y perfil global | Disponible |
| Selección de series e histórico de ventas | Disponible |
| Perfil estadístico por serie | Disponible |
| Pronósticos individuales y batería de cinco configuraciones | Disponible |
| Consulta, historial y visualización de pronósticos | Disponible |
| Comparación por corte y consolidación de tres cortes | Disponible |
| Simulación de reposición, registro A, A/B y A/B/C, historial y consulta de escenarios | Disponible y aceptada |

### Restricciones importantes del estudio

- Se trabajan **diez series representativas** identificadas por tienda y familia; no se pretende entrenar con todas las combinaciones de la competencia.
- El horizonte de cada pronóstico es de **15 días naturales**.
- Las técnicas centrales son **línea base estacional semanal, Random Forest e HistGradientBoosting**.
- La comparación utiliza **MAE, WAPE y RMSE**, y respeta la cantidad de ventas reales disponibles.
- Los tres cortes de validación son **16 de junio, 1 de julio y 16 de julio de 2017**. El período del **1 al 15 de agosto de 2017** se mantiene reservado para la evaluación final, no para escoger configuraciones.
- La simulación de inventario utiliza **parámetros hipotéticos**. Sus resultados sirven para estudiar escenarios de reposición, sin emitir órdenes de compra ni acreditar existencias reales.

## 11. Notas para revisores y docentes

**Para comprobar que el proyecto se ejecuta, no es necesario explorar todos los botones.** El camino mínimo de revisión es:

1. Verificar `http://127.0.0.1:8000/health`.
2. Abrir la dirección que muestra Vite y comprobar **FastAPI conectado**.
3. Confirmar las series en **Datos**. Cargar `train.csv` si la base está vacía.
4. Elegir **tienda 8 → BREAD/BAKERY** en **Histórico**.
5. Ejecutar la batería para **2017-06-16** en **Pronósticos**.
6. Comparar dos pronósticos del mismo corte en **Comparación → Por corte**.
7. Enviar un pronóstico a **Simulación**, registrar un escenario individual y abrirlo desde el historial.

Para una revisión ampliada, genere las mismas configuraciones en los tres cortes, consulte la consolidación y pruebe una comparación A/B o A/B/C de reposición.

**Los resultados de un modelo no son cifras de inventario disponible:** son estimaciones de demanda. La evaluación confronta esas estimaciones con observaciones históricas, sin utilizar información futura como dato conocido al momento de producir cada pronóstico.

### Referencias

- [Repositorio del proyecto](https://github.com/darc182/tesis-prediccion-demanda).
- [Conjunto de datos público de Favorita en Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data).
- [Documentación de FastAPI](https://fastapi.tiangolo.com/).
- [Documentación de Vite](https://vite.dev/guide/).

---

**Autor del desarrollo:** Darwin Cachimil.  
**Naturaleza:** trabajo académico, sin vinculación operativa con Corporación Favorita.
