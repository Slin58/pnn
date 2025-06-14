# DL Framework - Dosch - Esswein - Goebel

Dies ist ein einfaches, selbst entwickeltes Deep Learning Framework, das die Verarbeitung des MNIST-Datensatzes mit einem vollständig verbundenen neuronalen Netzwerk demonstriert. 

## Verwendung

### 1. Voraussetzungen
Stellen Sie sicher, dass alle benötigten Abhängigkeiten installiert sind. Diese sind in der Datei requirements.txt aufgeführt und beschränken sich im Wesentlichen auf numpy und scipy (für das Laden des Datensatzes).

Installation:

**pip install -r requirements.txt**

### 2. Training und Testen starten
Nach der Installation der Abhängigkeiten kann das Training und Testen des Netzwerks durch Ausführen des folgenden Skripts gestartet werden:

**python main.py**

Folgende Schritte werden dabei automatisch durchgeführt:

* Laden des MNIST-Datensatzes

* Definition eines neuronalen Netzwerks mit mehreren Schichten

* Training des Netzwerks mit dem SGDTrainer

* Test des Modells auf den Testdaten

* Speichern der trainierten Modellparameter im Ordner networks_saved


### 3. Modell speichern & laden
Das trainierte Modell wird nach dem Training automatisch gespeichert. Möchten Sie stattdessen ein bereits gespeichertes Modell erneut laden, können Sie dazu in main.py die folgende Zeile aktivieren:

**network.load_params(folder_path="networks_saved", name="bestmodel")**

## Ergebnisse Neural Network

### Best Model:
* **Archtitektur 1**

   | **Epoch** | **Loss** | **Elapsed Time (s)** |
   |-----------|----------|----------------------|
   | 1         | 0.2545   | 36.17                |
   | 2         | 0.1100   | 36.22                |
   | 3         | 0.0700   | 36.02                |
   | 4         | 0.0465   | 36.50                |
   | 5         | 0.0323   | 35.99                |
   | 6         | 0.0221   | 35.93                |
   | 7         | 0.0162   | 35.85                |
   | 8         | 0.0123   | 36.10                |
   | 9         | 0.0083   | 62.59                |
   | 10        | 0.0067   | 33.19                |


### Architektur 1:
 * **Layers:** Input (784) --> Fully Connected (200) --> Sigmoid --> Fully Connected (80) --> Sigmoid --> Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.05
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.0067
   * Trainings-Zeit: 384.58 Sekunden
 *  **Test Genauigkeit:** 97.53%

### Architektur 2:
 * **Layers:** Input (784) --> Fully Connected (200) --> ReLu --> Fully Connected (80) --> ReLu --> Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.001
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.067
   * Trainings-Zeit: 367,50 Sekunden
 *  **Test Genauigkeit:** 95,46%

### Architektur 3:
 * **Layers:** Input (784) --> Fully Connected (512) --> Sigmoid --> Fully Connected (256) --> Sigmoid --> Fully Connceted (128) --> Sigmoid --> Fully Connected (80) --> Sigmoid --> Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.001
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.136
   * Trainings-Zeit: 1401,63 Sekunden
 *  **Test Genauigkeit:** 95,07%

### Architektur 4:
 * **Layers:** Input (784) --> Fully Connected (512) --> Sigmoid --> Fully Connected (256) --> ReLU --> Fully Connceted (128) --> Sigmoid --> Fully Connected (80) --> ReLu --> Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.001
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.0673
   * Trainings-Zeit: 1362.74 Sekunden
 *  **Test Genauigkeit:** 94,68%

### Architektur 5:
 * **Layers:** Input (784) --> Fully Connected (80) --> Sigmoid -->  Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.001
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.225
   * Trainings-Zeit: 117.33 Sekunden
 *  **Test Genauigkeit:** 92.61%

### Architektur 6:
 * **Layers:** Input (784) --> Fully Connected (80) --> Sigmoid -->  Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.05
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.015
   * Trainings-Zeit: 115.00 Sekunden
 *  **Test Genauigkeit:** 96.81%

### Architektur 7:
 * **Layers:** Input (784) --> Fully Connected (80) --> ReLu -->  Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.001
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.132
   * Trainings-Zeit: 113.13 Sekunden
 *  **Test Genauigkeit:** 95.16%



## Ergebnisse CNN

### Best Model:
* **Architektur 1**

   | **Epoch** | **Loss** | **Elapsed Time (s)** |
   |-----------|----------|----------------------|
   | 1         | 0.3578   | 252.65               |
   | 2         | 0.1914   | 356.54               |
   | 3         | 0.1529   | 250.19               |
   | 4         | 0.1370   | 248.70               |
   | 5         | 0.1279   | 247.60               |
   | 6         | 0.1130   | 247.24               |
   | 7         | 0.1074   | 247.84               |
   | 8         | 0.0918   | 253.08               |
   | 9         | 0.0862   | 248.20               |
   | 10        | 0.0670   | 255.26               |


### Architektur 1
 * **Layers:** Input (28,28,1) --> Conv2D (26,26,2) --> Pooling_Max (13,13,2) --> Flatten (338) --> Fully Connected (200) --> ReLu --> Fully Connected (80) --> ReLu --> Fully Connected (10 Klassen) --> Softmax
 * **Training:** 
   * Lern-Rate: 0.0002
   * Loss: Cross Entropy
   * Loss (Epoche 10): 0.0670
   * Trainings-Zeit: 2610.03 Sekunden
 *  **Test Genauigkeit:** 96.28%