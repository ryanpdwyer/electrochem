# CLAUDE.md - AI Assistant Guide for Electrochem

## Project Overview

**Electrochem** is a Python application for electrochemistry experiments using hardware instrumentation control. It supports cyclic voltammetry (CV) and electrochemical impedance spectroscopy (EIS) measurements using:

- **Solartron Potentiostat** - via GPIB/PyVISA protocol
- **Digilent Analog Discovery** - via ctypes bindings to the DWF (Digilent WaveForms) library

**Author:** Ryan Dwyer
**Python Version:** 3.8+
**Package Manager:** Poetry

## Codebase Structure

```
electrochem/
├── electrochem/              # Main source code package
│   ├── __init__.py           # Package version (0.1.0)
│   ├── cvnew.py              # Primary cyclic voltammetry implementation
│   ├── cv.py                 # Legacy CV implementation
│   ├── solartron.py          # Solartron potentiostat GUI and control
│   ├── dwf_pythonic.py       # Pythonic wrapper for Digilent WaveForm DLL
│   ├── dwfconstants.py       # Constants for DWF hardware library
│   ├── waveforms_pythonic.py # Pythonic waveforms library interface
│   ├── analog_discovery_ex.py      # Basic Analog Discovery example
│   ├── analog_discovery_ex4.py     # Advanced Analog Discovery GUI
│   ├── test-ad-impedance.py        # EIS testing for Analog Discovery
│   ├── AnalogNetwork_Analyzer.py   # Network analyzer functionality
│   ├── AnalogIn_Acquisition.py     # Analog input data acquisition
│   └── AnalogOut_Sine.py           # Analog output sine wave generation
├── tests/                    # Unit tests (minimal coverage)
│   └── test_electrochem.py   # Version test only
├── pyproject.toml            # Poetry configuration
├── poetry.lock               # Locked dependencies
└── README.rst                # Documentation (empty)
```

## Key Components

### CV Class (`electrochem/cvnew.py`)

The primary class for cyclic voltammetry experiments:

```python
cv = CV(rv)  # rv is a PyVISA resource or RVMock for testing
cv.setup_cv(V1, V2, V3, V4, rate, segments=4, Irange=0, Ilim=3)
cv.run()     # Execute the experiment
cv.stop()    # Stop and reset
```

**Important attributes:**
- `current_ranges_dict` - Maps current range names to device codes
- `current_limits_dict` - Maps current limit names to device codes
- `data` - Dictionary storing experiment data keyed by experiment number

### RVMock (`electrochem/cvnew.py`)

Mock class for testing without hardware. Simulates an RC circuit response:

```python
rv = RVMock()
cv = CV(rv)  # Use mock instead of real hardware
```

### GUI Components

- **CVGUI** (`solartron.py`) - Wraps CV class with PySimpleGUI interface
- **GPIBController** (`solartron.py`) - Manages GPIB instrument connections
- **AnalogDiscovery** (`solartron.py`) - Wrapper for Digilent device control
- **Timer** (`solartron.py`) - Simple timer widget for experiments

### Hardware Communication

**Solartron Commands:** Two-letter codes followed by values (e.g., `PV0.5` sets polarization voltage)
- `PO` - Potentiostat/galvanostat mode
- `PV` - Polarization voltage
- `PW` - Polarization on/off
- `SW` - Sweep mode
- `RR` - Current range
- `IL` - Current limit

**DWF Library:** Uses ctypes for multi-platform support:
```python
if sys.platform.startswith("win"):
    dwf = cdll.dwf
elif sys.platform.startswith("darwin"):
    dwf = cdll.LoadLibrary("/Library/Frameworks/dwf.framework/dwf")
else:
    dwf = cdll.LoadLibrary("libdwf.so")
```

## Development Workflow

### Setup

```bash
# Install dependencies
poetry install

# Activate virtual environment
poetry shell
```

### Running Applications

```bash
# Run CV GUI with real hardware
python -m electrochem.cvnew

# Run CV GUI in test mode (mock hardware)
python -m electrochem.cvnew test

# Run Solartron GUI
python -m electrochem.solartron

# Run Solartron GUI in test mode
python -m electrochem.solartron test
```

### Testing

```bash
# Run tests
pytest

# Run tests with verbose output
pytest -v
```

### Building Executables

```bash
# Create standalone executable (PyInstaller)
pyinstaller electrochem/cvnew.py
```

## Dependencies

**Production:**
- `pyvisa` (^1.11.3) - GPIB/hardware instrument communication
- `pyvisa-py` (^0.5.3) - Pure Python PyVISA backend
- `numpy` (^1.20.2) - Numerical computing
- `matplotlib` (^3.4.2) - Data visualization
- `PySimpleGUI` (^4.40.0) - GUI framework
- `json-tricks` (^3.15.5) - JSON serialization with numpy support
- `munch` (^2.5.0) - Dot-accessible dictionaries

**Development:**
- `pytest` (^5.2) - Testing framework
- `pyinstaller` (^4.3) - Executable builder

## Code Conventions

### Naming

- Classes: `PascalCase` (e.g., `CV`, `CVGUI`, `RVMock`)
- Functions/methods: `snake_case` (e.g., `setup_cv`, `measure_ocp`)
- Constants: `snake_case` or dictionaries (e.g., `current_ranges_dict`)
- GUI keys: `--Component-Name--` format (e.g., `--CV-IRANGE--`)

### GUI Pattern

Components follow this pattern:
```python
class Component:
    def __init__(self):
        self.setUp()

    def layout(self):
        # Return PySimpleGUI layout list
        return [[sg.Text("...")]]

    def handle_events(self, event, window, values):
        # Handle GUI events
        pass

    def update(self, window, values):
        # Called on each window read timeout
        pass
```

### Threading

Long-running experiments use background threads:
```python
threading.Thread(target=function, args=(cv, values, window), daemon=True).start()
window.write_event_value('-THREAD-', 'done')  # Signal completion
```

### Data Storage

Experiment data is saved using `json_tricks` for numpy array support:
```python
from json_tricks import dump
with open(filename, 'w') as fh:
    dump(cv.data, fh)
```

## Important Patterns

### Hardware Communication Logging

All hardware writes are logged for debugging:
```python
def write(self, message):
    self.log.append((message, self.rv.write(message)))
```

### Experiment Data Structure

```python
cv.data[expt_number] = {
    'params': {...},  # Experiment parameters
    'data': np.array([...])  # Measurement data
}
```

### Plot Configuration

Experiments define plotting parameters:
```python
expt_plots_dict = {
    'Cyclic Voltammetry': {
        'ix': 0,           # X-axis data column
        'iy': 1,           # Y-axis data column
        'yscale': 1e3,     # Y-axis scaling (A to mA)
        'xlabel': "Potential vs. Ref (V)",
        'ylabel': 'Current (mA)'
    }
}
```

## Testing Without Hardware

Always use test mode for development without physical instruments:

```python
# In code
if test:
    rv = RVMock()
else:
    rm = pyvisa.ResourceManager()
    rv = rm.open_resource('GPIB0::4::INSTR')
```

```bash
# From command line
python -m electrochem.cvnew test
```

## Common Tasks

### Adding a New Experiment Type

1. Add setup method to `CV` class (e.g., `setup_new_experiment`)
2. Add corresponding start function (e.g., `startNewExperiment`)
3. Update `start_expt_dict` with the new experiment
4. Add plot configuration to `expt_plots_dict`
5. Add GUI layout column in `main()`

### Modifying Hardware Commands

Solartron commands are sent via `cv.write()`:
```python
cv.write("PV0.5")  # Set polarization voltage to 0.5V
cv.write("RR0")    # Set auto-range for current
```

### Reading Hardware Data

Data is read using `read_ascii_values`:
```python
data = self.rv.read_ascii_values(container=np.array)
# Returns: [xdata, ydata, xerr, yerr, time_components...]
```

## Platform Support

- **Windows** - Native DWF support via `dwf.dll`
- **macOS** - DWF via `/Library/Frameworks/dwf.framework/dwf`
- **Linux** - DWF via `libdwf.so`

Ensure the Digilent WaveForms SDK is installed for Analog Discovery hardware.

## Known Limitations

- Test coverage is minimal (only version test exists)
- Multiple CV implementations exist (`cv.py`, `cv0508.py`, `cvnew.py`) - prefer `cvnew.py`
- README.rst is empty
- No CI/CD configuration

## File Locations for Common Changes

| Task | File |
|------|------|
| CV experiment logic | `electrochem/cvnew.py` |
| Solartron GUI | `electrochem/solartron.py` |
| Analog Discovery control | `electrochem/dwf_pythonic.py` |
| DWF constants | `electrochem/dwfconstants.py` |
| Dependencies | `pyproject.toml` |
| Tests | `tests/test_electrochem.py` |
