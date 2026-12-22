from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

datas = [
    ("app.py", "."),
    (".streamlit", ".streamlit"),
    ("src", "src"),
    ("data/Top Indian Places to Visit.csv", "data"),
    ("data/attractions.csv", "data"),
    ("data/cleaning_report.json", "data"),
    ("outputs/evaluation_summary.json", "outputs"),
    ("outputs/evaluation_details.csv", "outputs"),
    ("outputs/benchmark_comparison.png", "outputs"),
    ("outputs/dataset_and_graph_overview.png", "outputs"),
]

datas += collect_data_files("streamlit")
datas += collect_data_files("altair")
datas += collect_data_files("plotly")
datas += copy_metadata("streamlit")
datas += copy_metadata("altair")
datas += copy_metadata("pandas")
datas += copy_metadata("plotly")
datas += copy_metadata("scikit-learn")

hiddenimports = (
    collect_submodules("streamlit")
    + collect_submodules("src")
    + collect_submodules("sklearn.feature_extraction", filter=lambda n: ".tests" not in n)
    + collect_submodules("sklearn.metrics", filter=lambda n: ".tests" not in n)
    + [
        "sklearn.utils._typedefs",
        "sklearn.utils._heap",
        "sklearn.utils._sorting",
        "sklearn.utils._vector_sentinel",
        "sklearn.neighbors._partition_nodes",
        "sklearn.preprocessing",
        "scipy.sparse.csgraph._validation",
        "plotly.graph_objects",
        "networkx",
    ]
)

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter", "matplotlib.tests"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="SmartTouristKG",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)
