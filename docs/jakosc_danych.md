| Problem | Zakres | Planowane działanie | Kto |
| :--- | :--- | :--- | :--- |
| Brakujące wartości w kolumnie average_playtime_forever_min oraz median_playtime_forever_min | całe kolumny | usunięcie zmiennych ze skryptu pobierającego dane oraz wykluczenie ich z dalszych rozważań | Norbert Kabziński |
| Brakujące wartości w kolumnie metacritic_score | ~83% rekordów | wykluczenie zmiennej z jej udziału w dalszej analizie | Paweł Lechowicz |
| | | | |
| Wysoka współliniowość: Informacje o cenie price_initial_usd i price_final_usd oraz popularności positive_reviews, negative_reviews, ccu | cały zbiór danych | Po analizie stwierdzono, że zmienne dostarczają osobno istotnie informacje pomimo wysokiej współliniowości z tego powodu zostaną w zbiorze. | Szymon Ciućka |
| W kolumnach publishers oraz developers puste wartości znakowe. | Cały zbiór | Pozostawienie zmiennych w zbiorze. Analiza wykazała, że brak wydawcy i developera do paru nie popularnych gier nie będzie miał większego wpływu na dalszą analizę | Szymon Ciućka |

## Podział danych, walidacja i ryzyko leakage

- Dane do modelowania są dzielone na **80% train i 20% test przed dopasowaniem przekształceń**; podział jest stratyfikowany i używa `random_state=42`. `target_is_evergreen` pomaga zachować proporcje klas przy podziale, ale nie jest predyktorem ani celem obecnego klasyfikatora.
- Cechy Silver wyliczane z danych pojedynczej gry nie korzystają z informacji o innych grach. Wyjątkiem jest agregat `genre_combo_yearly_supply`: jest liczony wyłącznie na train i mapowany na test, więc obserwacje testowe nie wpływają na jego wartości. Listy gatunków/kategorii, mediany do uzupełniania braków oraz `StandardScaler` są dopasowywane na części treningowej, a następnie stosowane do testu. W walidacji krzyżowej kodowanie cech jest dopasowywane osobno wewnątrz każdego foldu.
- Hiperparametry LightGBM są strojone przez Optunę (domyślnie 20 prób na model) w 5-fold CV wyłącznie na train. Klasyfikator optymalizuje AUC, a regresor RMSE w skali logarytmicznej. Test nie uczestniczy w strojeniu i służy do końcowej oceny. Ponieważ CV jest używane do wyboru parametrów, wynik CV może być optymistyczny; wynik testowy jest niezależniejszą oceną.
- Etykieta klasyfikacji `relative_hit` powstaje z tempa wszystkich recenzji (`reviews_per_day`), a jej progi 90. percentyla są dopasowywane na train; w CV próg jest liczony od nowa na treningowej części foldu. Klasyfikator `relative_hit` nie używa `reviews_per_day`, CCU ani przychodu jako predyktorów. Osobny model anomalii wykorzystuje `wilson_score` i `ccu_per_1k_reviews`.

### Ograniczenia interpretacji

- Brak bezpośredniego leakage z testu nie oznacza, że wszystkie cechy są historycznymi danymi dostępnymi przed premierą. Bieżące metadane Steam — np. kategorie, Workshop lub cena — mogły zmienić się po premierze. Nie mamy migawek point-in-time, więc nie można potwierdzić, że model stanowi prognozę możliwą do wykonania w dniu premiery.
- `relative_hit` opisuje względne tempo zbierania recenzji, zarówno pozytywnych, jak i negatywnych; nie jest miarą jakości ocen ani potwierdzonego sukcesu komercyjnego.
- Evergreen w notebooku jest analizą opisową aktualnego CCU, nie prognozą. Uwzględnia wyłącznie gry testowe starsze niż 365 dni; wśród nich evergreen oznacza `ccu >= 50`. Gry młodsze są pominięte, ponieważ nie miały pełnego okresu obserwacji.
- Szacunki przychodu oparte na liczbie właścicieli SteamSpy i cenie katalogowej są przybliżonym scenariuszem, a nie danymi o rzeczywistej sprzedaży lub zysku. Dla gier darmowych scenariusz oparty na cenie katalogowej wynosi zero i nie uwzględnia monetyzacji w grze ani DLC.
