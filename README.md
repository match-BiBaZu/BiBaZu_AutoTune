# BiBaZu AutoTune

Desktop-Anwendung zum Berechnen und Übernehmen von Parametervorschlägen für
einzelne Kippbewegungen. Bauteile kommen aus einer Roadmap oder einer manuell
geladenen STL. Die Hauptseite zeigt Ausgangs-/Zielpose, Parametereditor und
Berechnungsergebnisse; die Autotune-Einstellungen enthalten Geometrieprüfung
und Modell-/Anlagenparameter.

Die Anwendung arbeitet für Auswahl und Berechnung vollständig offline.
SPS-Verbindung, Live-Parameterübertragung und manuelle Bandbedienung sind optional.
Kamera, Variantenreihen und Versuchsdurchführung liegen in der separat startbaren
[GUI für Versuchsdaten und Training](https://github.com/match-BiBaZu/BiBaZu_AutoTune_Training) im eigenen Repository
`BiBaZu_AutoTune_Training`. Gemeinsames analytisches Modell, Posewerkzeuge und
SPS-Dienst bleiben in AutoTune; die Trainingsanwendung installiert dieses Paket
als Abhängigkeit. Die normale AutoTune-Oberfläche behält ihren bisherigen Ablauf.
Das Training-Repo erstellt Klassifikatoren für zwei oder drei Flipklassen aus geprüften Kampagnen.
Bestehende Versuchsbausteine und aufgezeichnete Daten bleiben erhalten.

## Forschungshintergrund

Das [analytische Modell](src/bibazu_autotune/analytical_model.py) in AutoTune schätzt den Düsendruck für Kippbewegungen. Den Forschungsansatz beschreiben Dasha Shieff et al. in [Just Add Air: Flexible Part Feeding Through Controlled Aerodynamics](https://match-bibazu.github.io/#paper-just-add-air) (WGP-Jahreskongress 2026, publikationsfertiges Manuskript).

[PDF herunterladen](https://match-bibazu.github.io/assets/papers/just-add-air-wgp-2026.pdf)

## Installation und Start

Python 3.11+ oder uv installieren, dann in diesem Repository:

```powershell
./Setup.ps1
./Start.cmd
# Nur offline berechnen (SPS-Verbindung deaktiviert)
./Start.cmd --demo
```

Die Datenerfassung wird in **`BiBaZu_AutoTune_Training`** mit dessen **`Setup.ps1`**
eingerichtet und mit **`Start.cmd`** gestartet. Zum Ausprobieren ohne SPS und Kamera
dort **`Start.cmd --demo`** verwenden.
Der Ablauf, die Kameraeinrichtung und das portable Datenformat stehen unter
[Experimentelle Datenerfassung](https://github.com/match-BiBaZu/BiBaZu_AutoTune_Training/blob/main/docs/experiments.md).

### ML-Empfehlung

Nach dem Training in **BiBaZu AutoTune Training** ein Bauteil und seine Ausgangs-
und Zielpose in AutoTune wählen. Auf der Hauptseite direkt **ML-Empfehlung …**
öffnen. AutoTune ermittelt offline die geeigneten Aufbauten aus Array, Düsen
und Offset. Im Dialog den Aufbau, die geplante Bandgeschwindigkeit, das Modell
und das Druck-/Impulsraster einstellen. **Raster bewerten** berechnet die
Klassenwahrscheinlichkeiten und, soweit verfügbar, den analytischen Überdruck
für die jeweilige Impulsdauer.
Im **Diagramm** zeigt die Heatmap die geschätzte Wahrscheinlichkeit je
Kombination. Die Klassen lassen sich umschalten. Eine Umrandung markiert die
Empfehlung, die Schraffur weist auf Extrapolation hin. Ein Klick zeigt die
Werte der ausgewählten Zelle und markiert die passende Zeile unter **Tabelle**.
Die pinkfarbene Linie in **Diagramm** und **Score-Map** zeigt den analytisch
berechneten, auf den SPS-Sollwert skalierten Referenzdruck. Die Linie ist auf
den ausgewerteten Druckbereich begrenzt. Bei reinem ML und Semi-PI ist die
Referenz eine von den Modelleingaben unabhängige Anzeigegröße.
Die regulären trainierbaren Modelltypen sind Gaußprozess, Random Forest und das
MLP mit zwei versteckten Schichten (32 und 16 Neuronen). Die Modellauswahl zeigt
den beim Training verwendeten Ansatz **Reines ML**, **Semi-PI Features** oder
**Physics-Informed Features** an.
Das Vier-Schichten-MLP und das ordinale MLP sind aus der aktiven Modellauswahl
ausgeschieden. Ihre bisherigen Modellartefakte und Prüfberichte dienen der
Versuchsdokumentation.
Unter **Residual Learning** stehen der **Residual-Gaußprozess (Regression)**,
das **Residual-MLP (Regression)** und der **Residual Random Forest** zur Verfügung.
Alle drei lernen die Differenz zwischen der One-Hot-Klasse eines Einzelversuchs
und dem physikalischen Prior im Wahrscheinlichkeitsraum. Die vorhergesagte
Korrektur wird zum Prior addiert und euklidisch auf den Wahrscheinlichkeitssimplex
projiziert. Der SPS-Referenzdruck der ersten Kippkante liefert den physikalischen
Ausgangspunkt und erscheint je Impulsdauer im Raster-Tooltip.
Der **Residual-Gaußprozess (Probit OvR)** und das **Residual-MLP (Logit)** bleiben
als weitere Residual-Ansätze verfügbar. Der Random Forest unter **Physics-Informed Features**
nutzt ebenfalls 300 Bäume.
Bereits gespeicherte ordinale Gaußprozesse können weiter ausgewählt werden.
Das geladene Modell bestimmt den Merkmalsatz. `physics-axis-v3` verwendet 21 Eingaben,
darunter drei binäre Merkmale für die Kippachse X, Y oder Z sowie die Differenz und das
Verhältnis zwischen SPS-Druck und SPS-Referenzdruck. Länge, Breite, Höhe und
Kippkantenlänge werden in der Ausgangspose in Anlagenkoordinaten bestimmt. Ein
punktförmiger Kippkontakt hat eine Kippkantenlänge von 0 mm.
Die Vergleichsmerkmalsätze sind aufeinander aufbauend definiert. Alle verwenden
den aufgezeichneten Offset und acht Füllgrade der STL in der Ausgangspose.

| Merkmalsatz | Merkmale | Eingaben |
|---|---:|---|
| Reines ML (`ml-fill-2x2x2-axis-v2`) | 20 | SPS-Druck, Impulsdauer, Offset, Bandgeschwindigkeit, Verzögerung, Zielwinkel, drei Kippachsen-Indikatoren, Länge, Breite, Höhe, acht STL-Füllgrade |
| Semi-PI (`semi-pi-fill-2x2x2-axis-v2`) | 26 | Reines ML, zusätzlich Masse, Trägheitsmoment um die Kippachse, Schwerpunkt-Höhenzunahme, wirksamer Hebelarm, wirksame Strahlfläche und Kippkantenlänge |
| PI (`physics-fill-2x2x2-axis-v4`) | 29 | Semi-PI, zusätzlich analytischer Überdruck, Differenz und Verhältnis des SPS-Drucks zur SPS-Referenz |
| Residual PI (`residual-fill-2x2x2-axis-v4`) | 30 | PI, zusätzlich SPS-Referenzdruck für den analytischen Prior |

Reines ML und Semi-PI erhalten ihre Vorhersagen ohne analytische Druckmerkmale.
Der zusätzliche SPS-Referenzdruck bei Residual Learning ist Teil des jeweiligen
physikalischen Priors. Modelle der weiterhin unterstützten Modelltypen können
auch mit früheren Merkmalsversionen verwendet werden.

Die drei Residual-Regressionsmodelle verwenden in der aktuellen Version 30
Eingaben, davon 28 für den Regressor. Die gemeinsame Implementierung liegt in
`src/bibazu_autotune/ml/residual_learning/probability_regression.py`. Dort lassen
sich die Prior-Standardwerte `a=2`, `b=1000 mbar`, `c=1`, `epsilon=0.02`
und `prior_weight=1` sowie die GPR- und MLPRegressor-Hyperparameter einstellen.
Die RF-Hyperparameter liegen weiterhin in `random_forest.py`. Der Faktor
`c` greift nur bei der Prior-Berechnung. Gespeicherte Residual-Regressionsmodelle
enthalten ihre trainierten Prior- und Regressor-Einstellungen in der skops-Datei
und den Modellmetadaten. Die bisherigen RF-Artefakte verwenden ihre historischen
Standardwerte und behalten ihre Modellkennung.
Die aktuellen Füllgradversionen berechnen gemeinsame Dreieckskanten einheitlich und
entfernen den STL-Ursprungsversatz vor der Voxelisierung. Frühere Merkmalsversionen
verwenden weiterhin die ursprüngliche Berechnung. Für die korrigierten
Füllgrade ist ein neues Training erforderlich.
`H` zeigt von der aktiven Bandfläche weg, `L` folgt der Kippkante im vorgesehenen
Drehsinn und `Q = H × L`. In Namen wie `fill_h1_q0_l1` steht 0 für die untere
Koordinatenhälfte und 1 für die obere. Die Füllgrade gelten für das gesamte
Druck-/Impulsraster. Die Tooltips nennen jede Zelle außerhalb ihrer Trainingsspanne.
Der Vorschlag zeigt das Paar mit dem höchsten Score. Die geschätzte
Wahrscheinlichkeit für `flipped` am Rasterpunkt zählt zu 90 %, ihr Mittelwert
an den benachbarten Punkten einschließlich der Diagonalen zu 8 %. Niedrigerer
Druck und kürzere Impulsdauer gehen mit je 1 % Gewicht ein. Den Score zeigen
die **Score-Map** und die Tabelle. Die verfügbaren Klassenwahrscheinlichkeiten
und der analytische Überdruck sind ebenfalls ablesbar. Die Suche ändert keine
Editor- oder SPS-Parameter.
Bei zwei trainierten Klassen beziehen sich die Wahrscheinlichkeiten auf diese
beiden Klassen. In der Spalte der fehlenden Klasse steht ein Strich.

Unbekannte Bauteile und Punkte außerhalb der beobachteten Merkmalsspannen werden
gekennzeichnet. Bei einem ungeprüften Modell fehlt eine Bewertung auf
zurückgehaltenen Bauteilen. Beide Programme müssen mit passenden Versionen der
ML-Abhängigkeiten installiert sein. `Setup.ps1` installiert diese mit.

Der normale Start öffnet die Oberfläche offline. Erst **SPS verbinden** startet
die eigene, fensterlose PLC-API auf einem freien Loopback-Port. Die Oberfläche
spricht ausschließlich über HTTP mit dieser API; nur der API-Dienst greift über
ADS auf die SPS zu. Der Verbindungsaufbau übernimmt keine Maschinen-Standardwerte
und startet das Band nicht. Mit `--demo` bleibt die SPS-Verbindung deaktiviert.

Vor **SPS verbinden** die Pressure-GUI schließen: Der API-Dienst verwendet denselben
Windows-Prozess-Lock `Local\BiBaZuPlcControl` wie die vorhandenen Maschinenanwendungen.
Bei belegter SPS kann AutoTune offline weiterverwendet und die Verbindung später
erneut versucht werden. Der Dienst verweigert Schreibzugriffe bei aktiver
Reorientation-Control-SPS-Ownership.

Die SPS-Verbindung ist konfigurierbar:

```powershell
./Start.ps1 --plc-ip 192.168.10.23 --ams-net-id 10.145.4.14.1.1 --ads-port 851
```

Die angegebenen PLC-Werte sind die Vorgaben der bestehenden Anlage. Eine passende
ADS-Route und die vorhandene SPS-/Tandem-Konfiguration werden vorausgesetzt.
Kalibrierung, Lichtschranken-Einrichtung und Roboterwinkel-Verstellung bleiben
in ihren bisherigen Werkzeugen. AutoTune liest deren Werte nur als Metadaten.

## Manuelle Array- und Bandsteuerung

Für die manuelle SPS-Bedienung ist keine Bauteilauswahl erforderlich.

1. **SPS verbinden** wählen. Ohne lokale Änderungen werden nur die aktuellen
   SPS-Werte gelesen; es werden weder Standardwerte geschrieben noch das Band gestartet.
2. Array-Aktivierung, Düsen, Impulsparameter und Bandgeschwindigkeit einstellen.
3. Gültige Änderungen werden nach **250 ms Eingabepause** automatisch geschrieben
   und zurückgelesen. **Parameter übernehmen** löst die Übertragung sofort aus.
4. **Band starten** und **Band stoppen** ausdrücklich bedienen. Ein neuer Bandstart
   wartet auf bestätigte Parameterwerte. Während normaler Bandfahrt bleibt der
   Editor bedienbar.

**Offset mit Bandsollwert** ist in einem neuen lokalen Parametersatz aktiviert
und wird bei der Kandidatenübernahme automatisch eingeschaltet. Die SPS verwendet
dann die eingestellte Bandgeschwindigkeit für den Auslösezeitpunkt; ohne Häkchen
verwendet sie die Lichtschranken-Geschwindigkeitsmessung. Der Offset bleibt in
beiden Fällen wirksam. Explizite Werte aus geladenen Profilen und dem SPS-Rücklesen
werden beibehalten; der Verbindungsaufbau erzwingt keine Änderung des Häkchens.

Berechnen und Bauteil-/Poseauswahl schreiben keine SPS-Werte. Erst die ausdrückliche
Kandidatenübernahme ändert den Editor und löst bei verbundener SPS dessen Live-Übertragung aus.
Dasselbe gilt für Änderungen im Editor und das Laden eines Parametersatzes.
Neuere Eingaben während einer Schreiboperation bleiben erhalten; älteres Rücklesen
überschreibt sie nicht. Ungültige Eingaben werden gemeldet und nicht übertragen.
Bei Verbindungs- oder Rücklesefehlern erfolgt keine automatische Wiederholung.

Ohne Verbindung bleiben Änderungen lokal und werden beim späteren Verbinden
abgeglichen. **Parameter sperren** sperrt Editor, Parameterdatei-Laden und
Ergebnisübernahme. Noch nicht gesendete Änderungen warten auf das Entsperren;
ein laufender Schreibauftrag wird abgeschlossen. Bandbedienung, Berechnung und
Ergebnisansicht bleiben verfügbar. Die Sperre bleibt über Verbindungswechsel
innerhalb derselben Sitzung erhalten.

Die SPS-Verbindung benötigt keine Kamera-API. Verbinden, Bauteilauswahl und
Berechnung legen keine experimentellen Run-Dateien an. Sitzungsende fordert
über den vorhandenen SPS-Dienst einen Bandstopp an.

## Separater Drucktest

`Start-Drucktest.cmd` oder `./Start-Drucktest.ps1` öffnet ein eigenständiges Testfenster.
AutoTune und Pressure Control vorher schließen, da der Test denselben exklusiven
SPS-Zugriff verwendet. Öffnen und **SPS verbinden** starten keinen Luftstoß.
**Testreihe starten** führt ausschließlich an **Array 2, Düse 1 / OpenValve5** aus:
20 bis 100 ms in 10-ms-Schritten, jeweils 1000–6000 mbar in 1000-mbar-Schritten
und fünf Wiederholungen. Das sind 270 Stöße, nach Impulsdauer, Druck und Wiederholung
sortiert. Die Reihe wird erst über **Testreihe starten** ausgelöst.
Zwischen Ventilschluss und dem nächsten Stoß liegen mindestens drei Sekunden.
Vor dem ersten Stoß jeder neuen Druck-/Impulsdauer-Kombination wird nach bestätigter
Parametereinstellung mindestens **fünf Sekunden Einschwingzeit** gewartet, auch zu
Beginn des Laufs und beim Wechsel der Impulsdauer zurück auf 1000 mbar.
Innerhalb der fünf Wiederholungen beträgt die Einschwingzeit mindestens eine Sekunde
und liegt innerhalb der Stoßpause. Die Wartezeiten werden in `run.json` dokumentiert.
Band und andere Düsen bleiben aus. Lichtschranke 4 muss frei sein.

**Abbrechen** verwendet eine separate HTTP-Verbindung und einen priorisierten SPS-Auftrag.
Jede Startanforderung besitzt eine ID; auch ein vor dem Start empfangener Abbruch sperrt
genau diese Anforderung. Fenster schließen oder Sitzung verlieren bricht die Reihe ab.
Einzelstöße werden SPS-seitig begrenzt; sie hängen nicht von einem Windows-Schließtimer ab.
Nach Abschluss werden Parameterwerte zurückgeschrieben, aber Arrays und Band bleiben aus.
Die frühere Array-Aktivierung wird nicht automatisch wiederhergestellt.

Aufzeichnung und Speicherung erfolgen im SPS-Dienst. Der Aufruf abonniert beide Rohwerte,
beide skalierten Druckwerte und den Ventilkommandostatus als zyklische ADS-Notifications
mit 1-ms-Serverzeitstempeln. **100 ms Vorlauf und 200 ms Nachlauf** werden gespeichert.
Das ist kein neuer SPS-Puffer: Die EL3068- und Sensor-Aktualisierung begrenzen zusätzlich
die physikalische Messauflösung. Vor dem ersten Stoß werden gemeinsame, lückenlose
Zeitstempel geprüft. Fehlende Werte werden nicht interpoliert; unvollständige Messungen
werden gespeichert, aber von Mittelwerten ausgeschlossen und die Reihe wird angehalten.

Unter `data/pressure_tests/<Anforderungs-ID>/` liegen `run.json`, `summary.csv`,
die gemeinsame Rohdatendatei `samples.csv`,
`combinations.csv`, pro Stoß `pulse_NNN.csv` und die unveränderten ADS-Ereignisse
`pulse_NNN_notifications.csv`. Die Tabelle zeigt Spitzenwert und Mittelwert während
des Öffnungskommandos. Die skalierte Druckkurve ist nach jedem Stoß auswählbar.
Die SPS-Skalierung `Rohwert * 10 / 32767` bleibt vorläufig; sie ist noch nicht anhand
des Sensortyps bestätigt. Es wird keine Korrektur im analytischen Modell vorgenommen.

Die SPS benötigt nur die optionale Kurzimpuls-Erweiterung ihrer bestehenden
Kalibrierfunktion: drei zusätzliche Variablen und eine begrenzte Ergänzung von
Validierung und automatischem Ventilschluss. Normaler Kalibrierbetrieb, bestehende
Watchdogs, E/A-Zuordnung und die normale Anlagenlogik bleiben bestehen.
`tools/install_pressure_test_plc.py <MAIN.TcPOU>` zeigt den Quelltextpatch;
`--apply` schreibt ihn mit Sicherungskopie (`.TcPOU.before-pressure-test-v2`).
Er unterstützt auch die bisherige Kurzimpuls-Version 1 (20/50/100 ms) und erweitert
sie auf Version 2; vorhandene Sicherungen und Messläufe bleiben erhalten.
Der Installer lädt nichts auf die SPS.
Die neue Quelle anschließend in TwinCAT bauen und laden. Das Testfenster verweigert
den Start ohne `ProbeCalibrationTimedPulseVersion = 2`.

Nur für ausdrücklich angeforderte automatische Ausführung steht
`./Start-Drucktest.ps1 --auto-run` zur Verfügung; dieser Aufruf verbindet und startet
die Reihe im sichtbaren Fenster. Der normale Aufruf wartet auf den Startbutton.

## Bauteilauswahl und Berechnung

1. Auf der **Hauptseite** den Einstieg wählen:
   - **Roadmap laden:** vorhandene Auswahl von Bauteil und Transition. Ausgangs-/Zielpose
     und Drehkommando werden aus der Roadmap übernommen. Mehrstufige Bewegungsfolgen
     bleiben analytisch nicht unterstützt und werden mit einem Grund angezeigt.
   - **Aus STL laden:** eine STL wählen und den Dialog **Bauteil und Posen** öffnen.
     Bauteilname ist mit dem Dateinamen vorbelegt, Importeinheit standardmäßig mm
     (alternativ cm oder m).
2. Bei manueller STL die Ausgangslage mit **±X/±Y/±Z** ausrichten. Der einstellbare
   Drehschritt beträgt anfangs **90°**. **STL-Lage zurücksetzen** stellt die originale
   STL-Orientierung her. Die Achsen beziehen sich auf die dargestellte Rinne.
3. Das Kippziel über **Achse, Drehsinn +/− und Winkel in Grad** festlegen;
   Vorgabe **Y, positiv, 90°**. Ein einzelner Winkel muss größer 0 und höchstens
   360° sein. Die Zielpose entsteht durch diese Drehung aus der Ausgangspose.
   Beide Vorschauen aktualisieren sich sofort; Auflage an Y=0 und Z=0 wird
   automatisch dargestellt. Quaternionen werden nur intern verwendet.
4. Mit **Bauteil übernehmen** bestätigen. Abbrechen erhält die bisherige Auswahl
   samt Ergebnissen. **Bauteil und Posen bearbeiten** auf der Hauptseite öffnet den
   Dialog erneut. **STL zuordnen / ersetzen** ordnet eine fehlende oder andere
   Datei zu. Bei einer Roadmap bleiben dabei deren Posen und Transition erhalten.
   Für einen geladenen manuellen Parametersatz ohne STL muss die zugeordnete Datei
   den gespeicherten Inhaltshash besitzen; ein neues Bauteil über **Aus STL laden** wählen.
5. Unter **Autotune-Einstellungen → Geometrie prüfen** Abmessungen, Fläche,
   Volumen, Schwerpunkt, Masse und Trägheit mit CAD-Werten vergleichen. Die Tabellen
   zeigen praktische Einheiten und SI-Werte; beide Tensoren stehen als X/Y/Z-Matrix
   daneben. **Geometriewerte kopieren** kopiert den Bericht mit Einheiten.
   Nicht verfügbare Werte sind gekennzeichnet, alte Ergebnisse werden beim
   Neuimport ausgeblendet. STL-Auswertung und Modellberechnung laufen im Hintergrund.
6. Unter **Modell und Anlage** die Bereiche prüfen:

   | Bereich | Einstellungen |
   | --- | --- |
   | **Material und Kippen** | Dichte (Standard 1294 kg/m³), Schwerkraft, Neigung und Kontakt-Toleranz |
   | **Düsen und Luftstrahl** | Öffnungen, Durchmesser, Teilung, Breiten, Abstand und Strahlöffnungswinkel |
   | **Treffer und Offset** | Treffergewichte, Randabstand, relative Einrückung und feste Reserve |
   | **Analytischer Druck** | Strömungsbeiwerte, Isentropenexponent und Umgebungsdruck |
   | **SPS-Druckskalierung** | Koeffizienten a/b für den SPS-Sollwert |
   | **Montage je Array/Düse** | Reihenmitten, Achsen und X-Versätze, nach Array filterbar |

   Bereichswechsel erhalten Eingaben und Ergebnisse. Modell- und Montagestandards
   werden weiterhin getrennt gespeichert. Datei- und Poseauswahl befinden sich
   ausschließlich auf der Hauptseite, nicht in den Einstellungen.
7. Auf der Hauptseite **Impulsdauer je Array** im Parametereditor einstellen und
   **Berechnung durchführen** wählen. Arrays und Düsen müssen dafür nicht aktiviert
   sein; eine SPS-Verbindung ist nicht erforderlich. Fehlende Voraussetzungen werden angezeigt.
8. Einen Kandidaten in den **Autotune-Ergebnissen** auswählen. Tabelle, Trefferbild
   und Details zeigen analytischen Druck, skalierten SPS-Sollwert, erforderliche
   Kraft und Offset. Bei positiver Bandgeschwindigkeit übernimmt
   **Ergebnisse in Ausgangswerte schreiben** den skalierten Druck und Offset in den
   aktuellen Parametersatz. Das Array wird aktiviert, genau die automatisch gewählten
   Düsen eingeschaltet und **Offset mit Bandsollwert** aktiviert. Andere Arrays,
   Impulsdauer, Verzögerung und Bandgeschwindigkeit bleiben erhalten.

Die ungerundeten Übernahmewerte müssen endlich und innerhalb **0–6000 mbar** und
**0–5000 mm** liegen. Erst danach wird kaufmännisch auf ganze mbar und 0,1 mm
gerundet. Fehler brechen die gesamte Übernahme ab; fehlende Skalierung wird nicht
durch den analytischen Druck ersetzt. Referenzbereichs- und Strömungswarnungen
bleiben sichtbar und verhindern eine Übernahme innerhalb der SPS-Grenzen nicht.

**Datei → Parametersatz laden/speichern** verwaltet genau einen Parametersatz im
Pressure-Profilformat Version 13. Das Speichern schreibt keine SPS-Werte.
Auch ältere Pressure-Profile ohne Bauteilkontext werden unterstützt; beim Laden
bleibt eine bereits gewählte Roadmap oder STL erhalten. Ein Parametersatz kann
auch ohne Bauteilauswahl gespeichert werden.
Bauteilkontext und Posen werden als Metadaten gespeichert, STL-Datei, geometrische
Auswertung und Modellparameter nicht eingebettet. Eine STL kann beim Laden erneut
zugeordnet werden. Alte manuelle Posen ohne Drehkommando bleiben lesbar; bei einer
mehrdeutigen Orientierung, insbesondere 180°, muss der Drehsinn im Pose-Dialog
bestätigt werden. +180° und −180° bleiben danach getrennt gespeichert.

Geometrie, Importeinheit und Berechnungsergebnisse sind Sitzungsdaten. Modell- und
Montagestandards werden nur mit ihren ausdrücklich beschrifteten Schaltflächen
gespeichert. Die analytische Rechnung ist weiterhin eine Näherung; ML-Korrektur
ist noch nicht implementiert.

### Analytischer First Guess

Das Modell berechnet einen Vorschlag je passender Array-/Dreiergruppe unabhängig
von den Aktivierungen im Editor. Die vier Arrays besitzen jeweils sechs schaltbare
Düsen. Düsen **2/3 verlängern die acht Öffnungen von Düse 1**, Düsen **5/6** entsprechend
die von Düse **4**. Jede Düse hat weiterhin acht gemeinsam gespeiste Öffnungen.

| Arrays | Düsen 1–3: Kippachse | Düsen 4–6: Kippachse | Luftstrom |
| --- | --- | --- | --- |
| 1, 3 | Z | X | +Y, normal zu Y=0 |
| 2, 4 | Y | X | +Z, normal zu Z=0 |

Diese Zuordnung und die Reihenmitte relativ zur Rinnenkante sind unter
**Montage je Array/Düse** einstellbar. Die Standardwerte der Düsen 1–3 sind
**12,44 / 37,32 / 62,20 mm**. Für die X-Düsen 4–6 beträgt die Reihenmitte
standardmäßig **0 mm**. Für die automatische X-Offsetberechnung muss die
eingetragene Reihenmitte einen vollständigen Strahltreffer mit Randabstand ermöglichen.
Die Außenkante des Düsenblocks ist mit der inneren Rinnenkante ausgerichtet;
die Maße verwenden somit denselben Nullpunkt wie die Bauteilpositionierung.
Für Y/Z bezeichnet die Reihenmitte die Mitte der quer zur Fahrtrichtung liegenden
Lochreihe. Für X bezeichnet er den konstanten Y- beziehungsweise Z-Abstand der
längs zur Fahrtrichtung liegenden Lochreihe von der Rinnenkante.

Alle **24 Montagepositionen** werden einzeln erfasst. Für die entlang X liegenden
Reihen zusätzlich den **X-Versatz der Reihenmitte zur Referenzdüse 4** eingeben;
negative Werte sind erlaubt. Die gemessenen Vorgaben für Düse 4/5/6 sind
**0 / 24,88 / 49,76 mm**; derselbe Düsenmittenabstand gilt für alle vier Arrays.
Die Referenzdüse hat Versatz 0. Bei angepassten
Achszuordnungen gilt entsprechend Düse 1 als Referenz der ersten Gruppe.
**Fehlt ein Montagemaß einer Dreiergruppe, bleibt deren Arrayvorschlag gesperrt.**
Achsen und Strahlrichtung müssen innerhalb einer Gruppe übereinstimmen.

**Automatische Zuschaltung:** An jeder untersuchten Offsetposition wird geprüft,
welche Düsen mindestens einen vollständigen Strahltreffer **einschließlich Randabstand**
besitzen. Nur diese Düsen werden eingeschaltet. Bei einer 20 mm breiten bestrahlten
Fläche kann das ausschließlich Düse 1 sein; bei größeren Flächen kommen Düse 2 und 3
hinzu. Entscheidend sind die tatsächlichen Montagepositionen und die Mesh-Projektion
einschließlich Aussparungen. Eine Düse mit ausschließlich Teiltreffern bleibt aus.
Auch **nur Düse 2** ist möglich: Vorgänger werden nicht zwangsweise mitgeschaltet.
Für eingeschaltete Düsen gehen die Treffergewichte aller Öffnungen in die
wirksame Fläche ein. Die Kandidatentabelle nennt die automatisch ausgewählten Düsen.

Unter **Düsen und Luftstrahl** gelten acht Öffnungen mit gemessenem **Radius 0,4 mm**,
also **Durchmesser 0,8 mm**, und **2,8 mm Lochmittenabstand**.
Der Abstand von erster zu letzter Lochmitte ist damit **7 × 2,8 = 19,6 mm**;
die Außenbreite über die Öffnungskanten beträgt **19,6 + 0,8 = 20,4 mm**.
Beide Breiten werden in der GUI getrennt angezeigt. Sie bezeichnen die Öffnungen,
während **24,88 mm** der Abstand zwischen zwei Düsenmitten ist.
Weitere Vorgaben sind **17,4 mm Düse–Bauteil-Abstand**, 20° Strahlöffnungswinkel,
1 mm zusätzlicher Randabstand, **10 % Einrückung je Seite für Y/Z**,
c_d=1, c_m=0,47, c_c=1, κ=1,4, 1,013 bar absoluter Umgebungsdruck und g=9,81 m/s².
Außenbreite und Teilung werden gekoppelt editiert.
Der Abstand zwischen erster und letzter Lochmitte wird daraus berechnet. Der Konzentrizitätsfaktor
c_c ist ein expliziter Faktor und wird nicht aus einem einzelnen Bauteilradius abgeleitet.

**Startwerte speichern:** **Modellwerte aller Bereiche als Standard speichern**
übernimmt die physikalischen Modellparameter einschließlich Dichte und SPS-Skalierung
als Vorgaben für den nächsten Programmstart. Unter **Montage je Array/Düse** speichert
**Montagewerte aller Arrays als Standard speichern** die Reihenmitten und Achszuordnungen
aller Arrays, auch bei gefilterter Anzeige. Im Montagebereich wird nur diese
Montageschaltfläche angezeigt; in den übrigen Bereichen die gemeinsame Modellschaltfläche.
Beide Aktionen sind unabhängig; das Speichern der Montage überschreibt keine
Modellparameter und umgekehrt. Änderungen ohne Speichern gelten nur in der Sitzung.
Manuelle Achsen-/Drehwinkelkorrekturen gelten für den aktuellen Übergang und werden
nicht als allgemeine Startwerte gespeichert. Die Vorgaben liegen unter Windows in
`%APPDATA%\BiBaZuAutoTune\autotune_defaults.json`. Fehler beim Laden oder Speichern
werden im jeweiligen Bereich angezeigt; eine beschädigte Datei wird nicht stillschweigend
überschrieben. Weder das Speichern noch das Laden schreibt SPS-Parameter.
Alte Standarddateien (Version 1, bisher acht Montagepositionen) werden beim Laden
im Speicher auf 24 Positionen ergänzt. Gespeicherte Maße für Düse 1/4 bleiben erhalten;
fehlende Positionen verwenden die Programmvorgaben. Lokal gespeicherte Modell- und
Montagewerte haben Vorrang vor den Programmvorgaben. Erst bewusstes
Speichern schreibt das erweiterte Standardformat Version 2. Testreihen,
SPS-API und Pressure-Profilversion 13 bleiben unverändert.

X zeigt entlang des Bandes bergauf (Standardneigung α=2,2°); die Y-/Z-Querneigung
beträgt β=45°. In Anlagenkoordinaten gilt:

```text
g_vec = -g * (sin(α), cos(α)*sin(β), cos(α)*cos(β))
```

Das vollständige Mesh wird in die Ausgangspose gedreht und an Y=0/Z=0 angelegt.
Das Modell bestimmt die Kontakt-/Kippachse, transformiert Schwerpunkt und
Schwerpunkttensor und ergänzt für das Trägheitsmoment J um die Kippachse den
Steiner-Anteil. Die maximale potentielle Energie entlang der gewünschten Drehung
liefert Δh. Ein fehlender geeigneter Kontakt, eine Durchdringung der Auflageflächen
vor dem Kipppunkt oder ein vor dem Kipppunkt endender Drehwinkel sperren die Druckberechnung.
Mehrstufige Routen werden noch nicht berechnet. Bei mehrdeutigen manuellen Posen
werden Achse und Drehsinn im Dialog auf der Hauptseite bestätigt; sie müssen zur Zielpose passen.

Ein eindeutiger Auflagepunkt kann die vorgegebene Kippachse auch bei eckigen
Bauteilen festlegen. Blockiert ein Überhang die Drehung, sucht AutoTune einen
tragenden Abschnitt mit konstantem Querschnitt. Das bis zum Bauteilende verlängerte
Profil bestimmt die feste Ersatzachse. Masse, Schwerpunkt, Trägheit, Strahltreffer
und Freigängigkeitsprüfung basieren auf der Original-STL. Die Ergebnisdetails zeigen
den Profilabschnitt, wenn die Ersatzachse verwendet wird.

Bei einer erkannten kreisförmigen Stirnfläche kann der Kontakt ein Punkt am
Stirnrand oder am Ende des Mantelkontakts sein. Durch diesen Punkt `P` verläuft
die feste Kippachse in Richtung der vorgegebenen Drehachse `e`. Die Gerade lautet
`P + s·e`. Die Rechnung für Trägheitsmoment, Schwerpunkterhöhung und Hebelarm
verwendet diese Gerade. Die Erkennung prüft die ebenen Stirnflächen in der
Ausgangspose anhand der STL-Außenkontur. Die Drehung um die eindeutig erkannte
Längsachse sperrt Druckvorschlag, Übernahme und ML-Empfehlung. Ein berechenbarer
Offset bleibt in der Tabelle sichtbar.

Jede Öffnung erhält ein geometrisches Treffergewicht **0, 0,5 oder 1**, abhängig davon, welcher
Anteil ihres Strahlquerschnitts von der projizierten Bauteilfläche überdeckt wird.
Die Standardgrenzen sind **unter 25 % → 0**, **25 bis unter 75 % → 0,5** und
**ab 75 % → 1**. Die beiden Grenzen sind unter **Treffer und Offset** als Prozentwerte
einstellbar und können mit den Modellstandards gespeichert werden. Die Überdeckung
wird aus der Schnittfläche eines numerisch mit 512 Seiten angenäherten Strahlkreises
und der Bauteilprojektion bestimmt. Eine bloße Tangentialberührung zählt nicht;
Aussparungen werden aus dem vollständigen Mesh berücksichtigt.
Der zusätzliche Randabstand dient der Offsetauslegung und wird nicht von der
Trefferfläche abgezogen. Unter **Treffer und Offset → Y/Z-Offsetstrategie** ist
**Relativ zur Trefferfläche** voreingestellt. Nach Abzug von Strahlradius und
obligatorischem Randabstand werden die zusammenhängenden zulässigen X-Intervalle
für jede Öffnung bestimmt. Aus `[a, b]` wird bei der Vorgabe **10 % je Seite**
`[a + 0,10·(b−a), a + 0,90·(b−a)]`. Aussparungen und getrennte Flächen werden
einzeln behandelt und niemals durch die Einrückung überbrückt.

Die Einstellung **Einrückung je Seite [%]** gilt für beide Y/Z-Drehrichtungen und
ist von 0 bis einschließlich 50 % veränderbar: 0 % nutzt den gesamten zulässigen
Bereich, 50 % dessen Mitte. Die Einrückung schrumpft bei kurzen Bauteilen mit der
nutzbaren Fläche. Passt bereits der Strahl einschließlich obligatorischem
Randabstand nicht auf die Fläche, bleibt der Kandidat gesperrt.

Die alternative Strategie **Feste Reserve** verwendet weiterhin
**Feste Offsetreserve entlang X [mm]** (Vorgabe 5 mm). Diese wird für die relative
Y/Z-Auswahl **ersetzt und nicht addiert**. X-Kippbewegungen behalten die bisherige
zentrierte Auswahl mit fester Reserve. Zu kurze Intervalle für die feste Reserve
werden weiterhin abgelehnt. Seitliche Reihenabstände bleiben unverändert.

Strategie und Einrückung werden mit den Modellstandards gespeichert. Für fehlende
Einträge gelten beim Laden die relative Strategie und 10 % Einrückung. Vorhandene
Einträge behalten ihren Wert. Erst ausdrückliches Speichern aktualisiert die
Datei. Treffergewichte, Hebelarme, Kraft und Druck werden
an der neu gewählten Startposition berechnet. Band- und Kippbewegung während des
Impulses sowie Ventilverzögerungen werden nicht dynamisch simuliert.
Für Strahlradius r_j und wirksame Fläche gilt:

```text
r_j = y * tan(θ_j/2) + d_0/2
A_eff = sum(w_i * π * r_j²)  # Nur Öffnungen eingeschalteter Düsen.
ℓ_eff = sum(w_i * π * r_j² * ℓ_i) / A_eff
```

Gewicht 0,5 trägt die halbe Referenzstrahlfläche bei.
Für mehrere Düsen ersetzt der flächengewichtete Hebelarm ℓ_eff den Einzelhebelarm.
Die Einzelhebelarme ℓ_i folgen aus Auftreffpunkt, Kippachse und Strahlrichtung.
Der feste Offsetbezug bleibt bei Düse 1 beziehungsweise 4, auch wenn diese aus ist;
die erste aktive Öffnung wird nicht als neuer Nullpunkt verwendet.
Die dreistufige Bewertung nähert die Flächenüberdeckung an.
Beim BiBaZu-/SPS-Offset von **0 mm** liegt die **Mitte der Referenzdüse an der
Bauteilvorderkante**, entsprechend der Pressure-GUI. Bei einer quer zu X liegenden Reihe gilt
**x_Treffer = x_Vorderkante − Offset**. Der Modellwert wird direkt in den Editor
übernommen; ein Strahlradius darf dabei weder addiert noch erneut abgezogen werden.
Die frühere Konvention ab erster Strahlrandberührung wird nicht mehr verwendet.

Für eine rechteckige Fläche der Länge L mit `c = r_j + Randabstand` und
`f = 0,10` gilt `Offset_vorne = c + f·(L−2c)` und
`Offset_hinten = c + (1−f)·(L−2c)`, also bei 10 % **`c + 0,9·(L−2c)`**.
Mit 17,4 mm Düsenabstand, 20° Öffnungswinkel,
0,8 mm Lochdurchmesser und 1 mm Randabstand ergeben sich beispielsweise:

| Bauteillänge | Offset vorne | Offset hinten |
| --- | --- | --- |
| 80 mm | 11,6 mm | 68,4 mm |
| 20 mm | 5,6 mm | 14,4 mm |

Bei unregelmäßigen Konturen entscheidet das jeweilige zusammenhängende Intervall,
nicht die Bounding-Box. Bei längs zu X liegenden Reihen gilt zusätzlich der
vorzeichenbehaftete Abstand jeder Öffnung von der **Reihenmitte der Referenzdüse 4**
sowie der Montageversatz der Erweiterungsdüse. Der Schwerpunktabstand und der
tatsächliche Hebelarm zur Kippachse
werden getrennt ausgewiesen. Für Y/Z wird die äußerste Position mit positivem
Hebelarm gewählt, bei der zunächst möglichst viele Düsen mindestens einen vollständig
abgedeckten Strahl einschließlich Randabstand besitzen. Unter diesen Positionen
wird der größte positive wirksame Hebelarm gewählt, danach die höchste Gewichtssumme.
So schaltet eine geringfügig schräge Bauteilkante nicht unnötig weitere Düsen aus.
Für X wird die Mitte des längsten Offsetbereichs mit der
maximalen Zahl solcher vollständig abgedeckten Strahlen gewählt. Anschließend
bestimmen die wirksamen Treffergewichte die Kraftberechnung.

Für Zylinder mit kreisförmiger Stirnprojektion wird bei Y/Z der Durchmesser
als Länge `L` in dieselbe Offsetformel eingesetzt. Bei fester Reserve ersetzt deren
Millimeterwert den relativen Term `f·(L−2c)`. Liegt der Zylinder längs in
Förderrichtung, gilt für seine rechteckige Seitenprojektion die Quaderregel
mit der Bauteillänge, bei X mit der beschriebenen Zentrierung der Lochreihen.
Die Trefferprüfung verwendet die STL-Projektion. Auch wenn die Kippmechanik
scheitert, zeigt die Ergebnistabelle den berechenbaren Zylinder-Offset an.

Der erste STL-Oberflächentreffer in Strahlrichtung ergibt den lokalen Abstand jeder
beitragenden Düsenöffnung. Der eingestellte Abstand gilt an der
düsennächsten Bauteilebene. Mit dem daraus bestimmten lokalen Strahlradius `r`,
dem Referenzradius `r₀` und dem Faktor `f` wird das geometrische Treffergewicht
mit `max(0, 1 − f·(1 − (r₀/r)²))` multipliziert und auf 0,05 gerundet. Der Faktor
unter **Treffer und Offset** hat den Standardwert 1,0 und ist ab 0 in 0,1-Schritten
einstellbar. Faktor 0 deaktiviert die Abstandsgewichtung. Die wirksamen Gewichte fließen
in die Strahlfläche und den wirksamen Hebelarm ein. An ebenen, düsennächsten Flächen
entsprechen sie den geometrischen Gewichten. Geneigte, gewölbte und zurückliegende
Flächen werden anhand ihrer lokalen Abstände berücksichtigt.

Mit Impulsdauer Δt und Hebelarm ℓ wird die erforderliche mittlere Kraft berechnet:

```text
F_tip = sqrt(2 * J * m * g * Δh) / (Δt * ℓ)
```

Die Kraft-Druck-Beziehung folgt Gleichung (5.3), einschließlich des quadrierten
Konzentrizitätsfaktors:

```text
F_d = c_d * c_c² * c_m * A_st * p_1 * κ/(κ−1)
      * [(p_0/p_1)^((κ−1)/κ) − 1]
      * [d_1 / (d_1 + 2*y*tan(γ_k/2))]²
```

Dabei sind p_0 der absolute Düsendruck und p_1 = p_a der absolute Umgebungsdruck
in Pa, d_1 = d_0 der Öffnungsdurchmesser und y der Düsenabstand in m sowie γ_k
der volle Strahlöffnungswinkel (Eingabe in Grad, intern in Radiant).
Als Erweiterung für mehrere Strahlen wird A_st = A_eff = sum(w_i * π * r_j²)
über die Öffnungen aktiver Düsen verwendet; überlappende Strahlen werden addiert.
Diese Flächendefinition ist die gewählte Umsetzung der „Inflow Area“ im Modell.

Mit 2*r_j = d_1 + 2*y*tan(γ_k/2) ergibt sich die inverse Druckberechnung:

```text
K = c_d*c_c²*c_m*A_eff * p_a * κ/(κ−1) * (d_0/(2*r_j))²
p_0 = p_a * (1 + F_tip/K)^(κ/(κ−1))
p_g = p_0 − p_a
```

Vorwärts- und inverse Rechnung verwenden denselben Faktor K. Für c_c = 1 bleiben
die bisherigen Ergebnisse bis auf numerische Rundung unverändert; andere Werte
wirken jetzt quadratisch. `log1p`/`expm1` vermeiden Genauigkeitsverluste bei kleinen
Druckunterschieden. Die eingegebenen Koeffizienten werden nicht automatisch angepasst.

Alle Rechnungen verwenden SI-Einheiten. Die Kandidatentabelle zeigt Offset in mm,
Überdruck p_g in mbar und absoluten Druck p_0 in bar. Die Detailansicht zeigt
Kippkante, J, Δh, Kraft, Treffervektor, die Auftreffpunkte und beide Mittelpunktbezüge.
Die benötigte mittlere Gesamtkraft steht außerdem direkt in der Tabellenspalte
**Kraft [N]**; bei fehlgeschlagener Berechnung erscheint dort **—**.
Grüne Strahlkreise bedeuten Gewicht 1, orangefarbene ein Teilgewicht und rote Gewicht 0.
Das Trefferbild zeigt die **Förderbandrichtung (+X) von rechts nach links** als Pfeil.
Größere X-Koordinaten liegen links im Bild. In der X/Y-Draufsicht zeigt +Y nach
unten. In der X/Z-Seitenansicht zeigt +Z nach oben.
Welche Bauteilseite beaufschlagt wird, bestimmt der gewünschte Drehsinn zusammen
mit der Kippkante und der Strahlrichtung. Bei umgekehrtem Drehsinn wechselt für
Y-/Z-Drehungen die Kippkante und damit auch die Seite für den Kraftangriff.
Ausgeschaltete Düsen werden im Trefferbild vollständig ausgeblendet und beeinflussen
dessen Skalierung nicht. Die Ansicht zeigt die 8, 16 oder 24 Öffnungen der aktiven
Düsen mit Beschriftung **Düse.Öffnung**. Die Details enthalten weiterhin alle Düsen
zur Prüfung der Zuschaltgründe und unterscheiden geometrische
Überdeckung und wirksame Gewichte und nennen Zuschaltgrund, Volltrefferzahl und
Flächenbeitrag je Düse sowie die Einzelhebelarme.
Die Tabelle zeigt die Summe der Treffergewichte einschließlich halber Beiträge.
Die Details zeigen zusätzlich die tatsächliche Flächenüberdeckung je Öffnung und
den Vektor der vollständig
abgedeckten Strahlen einschließlich Offset-Randabstand aus.

**Druckbereiche:** 0,05–0,80 bar Überdruck ist der im Ausgangstext genannte
Referenzbereich der Modellparameter. Die SPS-Einstellgrenze liegt separat bei
**6 bar beziehungsweise 6000 mbar Überdruck**. Ein Wert kann innerhalb der SPS-Grenzen
liegen und trotzdem den Referenzbereich überschreiten. Außerdem setzt die verwendete
Strömungsgleichung nicht abgeschnürte Strömung voraus; bei den Standardwerten liegt
deren Grenze bei etwa 0,905 bar Überdruck. Die SPS-Freigabe bis 6 bar erweitert diese
Modellannahme nicht. Theoretische Werte außerhalb des Referenzbereichs, außerhalb der SPS-Grenzen oder
oberhalb der kritischen Strömungsgrenze werden unverändert mit Status angezeigt.
Der kritische Überdruck ist p_a * (((κ+1)/2)^(κ/(κ−1)) − 1). Es erfolgt keine Kappung.

**Empirische SPS-Druckskalierung:** Nach dem analytischen Modell wird der Sollwert
als `p_SPS = a * p_analytisch + b` berechnet. Alle Drücke sind Überdrücke;
intern werden Pa verwendet, in der GUI mbar. Der analytische Absolutdruck ist
kein Eingang der Skalierung. Unter **SPS-Druckskalierung** sind **Druckskalierung a [–]**
und **Druckskalierung b [mbar]** einstellbar. a muss endlich und positiv sein,
b endlich; beide Vorzeichen von b sind erlaubt. Die vorhandene Schaltfläche
zum Speichern der Modellstandards speichert auch diese Werte. Alte Standarddateien
erhalten fehlende Felder beim Laden im Speicher, ohne dabei überschrieben zu werden.

Die Standardwerte sind manuell vorgegeben: `a = 1,5485` und `b = 432,167 mbar`
(`43216,7 Pa` intern). Die Anwendung berechnet oder fittet diese Koeffizienten
nicht automatisch. Dieses eine Paar gilt vorläufig für **alle Arrays,
Düsenkombinationen und Impulsdauern**, ohne automatische Umschaltung.
Bereits gespeicherte a/b-Werte haben Vorrang vor den Standardwerten und müssen
für die neue Formel gegebenenfalls in den Eingabefeldern angepasst werden.
Beispiel: 2000 mbar analytischer Druck ergeben 3529,167 mbar SPS-Sollwert;
übernommen werden kaufmännisch gerundet **3529 mbar**. Mit a=1 und b=0 ist die
Skalierung neutral. Änderungen an a oder b verlangen eine neue Berechnung.

Spitzendruck und analytisch angenommener Druck sind damit empirisch zugeordnet;
die tatsächliche Kippwirkung sowie andere Düsen-/Versorgungszustände sind dadurch
nicht gesondert validiert. Die Details zeigen Formel, aktuelle Koeffizienten und
Herkunft. Die SPS-Druckgrenzen 0–6000 mbar werden am **skalierten** Wert geprüft;
Referenzbereich und Strömungsgrenze bleiben Prüfungen des analytischen Drucks.
Endliche Ergebnisse außerhalb der Grenzen bleiben sichtbar. Die Übernahme prüft
vor dem Runden und lehnt ungültige Werte ohne Kappung und ohne Teiländerungen ab.
Berechnungen allein schreiben keine Parameter; erst die ausdrückliche Übernahme
in den Editor löst dessen bestehende Live-Synchronisierung aus.

Die Strahlen aller zugeschalteten Düsen werden als additive Einzelstrahlen bei gemeinsamem Druck
angenommen. Strahlwechselwirkungen, Reibung und die Band-/Kippbewegung während
des Impulses sind nicht zusätzlich modelliert: Treffer und Hebelarm gelten am Impulsbeginn.

Geometrieauswertung, Einheit und Ergebnisse bleiben in der Sitzung; allgemeine
Modell- und Montagevorgaben können ausdrücklich als Startwerte gespeichert werden.
Testreihen und Pressure-Profile erhalten dadurch keine zusätzlichen Modellfelder.
Manuelle Pose-Kontexte speichern Bauteilname, STL-SHA-256, normalisierte Ausgangs-/
Zielorientierung und das ausdrücklich gewählte Drehkommando im Parametersatz.
Ein anderes Bauteil, ein anderer STL-Inhalt oder andere Orientierungen invalidieren
die Berechnung; es wird dabei kein Versuchs-Run angelegt. Eine Neuberechnung
der Roadmap findet nicht statt.

## Abgrenzung zur Versuchsaufzeichnung

Die normale AutoTune-Oberfläche berechnet Parameter und bedient bei Bedarf die SPS.
Sie enthält keine Kamera-Verbindung, Versuchsfreigabe, Aufnahmebedienung,
Variantenverwaltung oder Versuchsprotokollansicht.

`Engine`, `Strategy`, `RecipeStrategy`, bestehende Kamera-Clients und deren
Dateiformate bleiben als vorhandene Bausteine mit eigenen Tests erhalten.
Frühere Aufzeichnungen unter `data/runs/` werden nicht verändert oder gelöscht.
Experimentelle Datenerfassung und ML-Training liegen in `BiBaZu_AutoTune_Training`.
Bestehende Kampagnen unter `data/experiments/` können dort weiter verwendet werden.
Der vorhandene separate Drucktest bleibt unverändert.

## Roadmaps und Parametersätze

Über **Standardordner …** neben den Ladebuttons lassen sich getrennte Startordner
für Roadmap und STL festlegen. Die Einstellungen werden über Programmstarts
hinweg gespeichert und gelten auch für **STL zuordnen / ersetzen**. Leere Felder
oder nicht verfügbare Ordner verwenden die jeweilige Standardvorgabe.
Der Roadmap-Dialog verwendet dann `BIBAZU_ROADMAPS_DIR` oder
`Documents/BiBaZu_Roadmaps`; der STL-Dialog beginnt im Benutzerverzeichnis.
Ein Beispiel steht in [examples/roadmap.json](examples/roadmap.json).
Vorhandene Roadmaps, Meshes, Vorschaubilder und Consumer-Sidecars bleiben nutzbar.
Bei fehlender STL kann auf der Hauptseite eine Ersatzdatei zugeordnet werden.

Das Dateimenü lädt und speichert Pressure-Profile **Version 13**. Diese bleiben
in Pressure Control verwendbar. Bestehende Maschinenmetadaten werden erhalten,
jedoch keine Roboterwinkel oder Kalibrierwerte aus einer Datei auf Hardware übertragen.
Roadmaps verwenden `roadmap_transition`; manuelle Auswahl verwendet `trial_context`
mit `kind: "manual"`, Bauteilname, STL-Inhaltshash und normalisierten Posen.
Neue manuelle Kontexte speichern zusätzlich `rotation_axis` und `signed_angle_deg`;
beide werden gemeinsam und gegen die Zielorientierung geprüft. Ein Parametersatz
enthält höchstens einen Kontext. Quaternionen bleiben ein internes Speicherformat.

Dateien werden atomar ersetzt. Der Dateidialog beginnt unter `data/profiles/`
oder im zuletzt gewählten Ordner. Beim Laden werden alle Parameter validiert,
bevor die Auswahl und der Editor geändert werden. Bei bestehender SPS-Verbindung
werden die geladenen Editorwerte über die reguläre Live-Synchronisierung übertragen.

Alte Testreihen (`schema_version: 1`, `variants`) bleiben über die vorhandenen
Bibliotheksbausteine lesbar, sind aber nicht Teil des normalen Dateimenüs.
Beispiel: [examples/testreihe.json](examples/testreihe.json). Auch die alten
Run-/Trial-Dateien mit Parametern, Messreihen und Clip-Verweisen bleiben erhalten.
Der normale Berechnungsablauf erzeugt keine solchen Dateien.

## PLC-API separat betreiben

```powershell
./StartApi.ps1 --port 8765
# In einem zweiten Terminal:
./Start.ps1 --pressure-url http://127.0.0.1:8765
```

Alternativ: `bibazu-autotune-api` oder
`python -m bibazu_autotune.pressure_service`. Der externe Dienst bleibt beim
Schließen der Oberfläche aktiv; die Freigabe der Sitzung fordert einen Bandstopp
an. Die alte API der Pressure-GUI wird für diesen Workflow nicht benötigt.

Der Dienst bindet ausschließlich `127.0.0.1`. API-Dokumentation liegt auf seinem
Port unter `/docs`, das Schema unter `/openapi.json`. Der normale
AutoTune-Start baut keine Kamera-Verbindung auf; ein alter `--vision-url`-Parameter
wird für Startskript-Kompatibilität noch akzeptiert, aber nicht verwendet.

- `GET /api/v1/health`, `/capabilities`, `/state`
- `POST /api/v1/sessions`, `/sessions/heartbeat`; `DELETE /api/v1/sessions/current`
- `PUT /api/v1/parameters`; `GET /api/v1/operations/{operation_id}`
- `POST /api/v1/conveyor/start`, `/api/v1/conveyor/stop`

API-Version und Parameterformat bleiben bei Version 1. Sitzungen benötigen
keine Roadmap-Transition. Schreibaufrufe erfordern `X-Session-Id`; Heartbeats
erfolgen in der Oberfläche alle 0,5 Sekunden, die Sitzung verfällt nach 15 Sekunden. Operationen
laufen asynchron und prüfen ihre Sitzung erneut vor Schreibzugriffen. Ein
Parameteraufruf startet das Band nicht. Transitionen und Dateidialoge gehören
zur Oberfläche; es gibt keinen API-Endpunkt `profile/save-dialog`.

## Entwicklung und Tests

```powershell
uv run --extra dev pytest --basetemp .test-tmp
uv run --extra dev ruff check src tests
```

Alle Tests laufen ohne Nachbar-Repositories und ohne echte ADS-/Kameraverbindung.
Sie umfassen Memory-PLC, beide HTTP-Server mit synthetischer Kamera-API, GUI,
Roadmap-Auswahl, Profile sowie den isolierten Programmstart. Ein echter
Anlagenversuch einschließlich Kamera-/Lichtschrankensignal bleibt eine gesonderte
Abnahme. `Strategy` und `RecipeStrategy` bleiben für Variantenreihen erhalten;
`AutotunePipeline` ergänzt die unabhängigen Schnittstellen für die spätere Modellkette.

In `analytical_model.py` führt `AnalyticalModel.evaluate` durch die Berechnung:
Ausgangspose transformieren, Kippmechanik bestimmen, Strahlen platzieren und Druck
berechnen. `tipping_mechanics` trennt die Suche der Kontaktkante von der Prüfung
auf Durchdringung der Auflageflächen. Die Offsetsuche bewertet Positionen als
benannte `ImpactSolution`-Ergebnisse; `_centered_offset` enthält die Auswahlregel
für X und `_outermost_offset` die für Y/Z. Formeln, Treffergrenzen und numerische
Toleranzen sind davon unabhängig und bleiben unverändert.

Die portierten Roadmap-, Vorschau-, ADS- und Prozess-Lock-Bausteine stammen aus
BiBaZu Pressure Control und werden hier unter derselben MIT-Lizenz gepflegt.
