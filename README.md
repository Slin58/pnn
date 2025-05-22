# DL Framework - Dosch - Esswein - Goebel

## Eigenes Deep Learning Framework
Dies ist ein einfaches, selbst entwickeltes Deep Learning Framework, das die Verarbeitung des MNIST-Datensatzes mit einem vollständig verbundenen neuronalen Netzwerk demonstriert. 

### Verwendung

#### 1. Voraussetzungen
Stellen Sie sicher, dass alle benötigten Abhängigkeiten installiert sind. Diese sind in der Datei requirements.txt aufgeführt und beschränken sich im Wesentlichen auf numpy und scipy (für das Laden des Datensatzes).

Installation:

**pip install -r requirements.txt**

#### 2. Training und Testen starten
Nach der Installation der Abhängigkeiten kann das Training und Testen des Netzwerks durch Ausführen des folgenden Skripts gestartet werden:

**python main.py**

Folgende Schritte werden dabei automatisch durchgeführt:

* Laden des MNIST-Datensatzes

* Definition eines neuronalen Netzwerks mit mehreren Schichten

* Training des Netzwerks mit dem SGDTrainer

* Test des Modells auf den Testdaten

* Speichern der trainierten Modellparameter im Ordner networks_saved unter dem Namen test2


#### 3. Modell speichern & laden
Das trainierte Modell wird nach dem Training automatisch gespeichert. Möchten Sie stattdessen ein bereits gespeichertes Modell erneut laden, können Sie dazu in main.py die folgende Zeile aktivieren:

**network.load_params(folder_path="networks_saved", name="test2")**

### Ergebnisse
