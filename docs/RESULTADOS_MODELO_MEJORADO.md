# Resultados del Modelo Mejorado

## Mejoras Implementadas

1. **class_weight='balanced'** - Penaliza más los errores en la clase minoritaria
2. **OneHotEncoder** - Mejor encoding de variables categóricas vs LabelEncoder
3. **Threshold optimization** - Búsqueda del punto óptimo basado en ROI

---

## Script 1: baseline_improved_model.py

### Configuración
- Logistic Regression con class_weight='balanced'
- OneHotEncoder para product_category y size_purchased
- Threshold por defecto: 0.5

### Resultados (Threshold=0.5)

```
Accuracy: 55.35%
Precision: 32%
Recall: 66%
F1-Score: 43%

Confusion Matrix:
TN: 773  | FP: 722
FN: 171  | TP: 334
```

### Impacto de Negocio

```
Total cost: $10,153.80
Cost without model: $9,090.00
Net savings: -$1,063.80
Cost per customer: $5.08
ROI: NEGATIVO
```

### Análisis

**Mejora vs Baseline Original:**
- ✅ El modelo SÍ detecta devoluciones (recall=66% vs 0%)
- ✅ Captura 334 de 505 devoluciones reales
- ❌ Demasiados falsos positivos (722)
- ❌ ROI negativo (-$1,063)

**Problema:**
El modelo es muy agresivo prediciendo devoluciones. Esto genera 722 intervenciones innecesarias (FP) que cuestan $3 cada una = $2,166 desperdiciados.

---

## Script 2: optimal_threshold.py

### Análisis de Threshold

Se evaluaron thresholds desde 0.1 hasta 0.9 en incrementos de 0.01.

**Objetivo:** Maximizar net savings = (cost_without_model - cost_with_model)

### Threshold Óptimo Encontrado

```
Optimal threshold: 0.670
Precision: 51.61%
Recall: 3.17%
F1-Score: 5.97%

Confusion Matrix:
TN: 1,480 | FP: 15
FN: 489   | TP: 16

Net savings: $7.80
Savings per customer: $0.00
```

### Visualizaciones Generadas

**threshold_optimization.png** contiene 4 gráficos:

1. **Savings vs Threshold** - Muestra cómo cambia el ROI con diferentes thresholds
2. **Precision-Recall Trade-off** - Trade-off entre precisión y recall
3. **ROC Curve** - Capacidad de discriminación del modelo
4. **Precision & Recall vs Threshold** - Ambas métricas en función del threshold

---

## Script 3: final_model.py

### Comparación: Default vs Optimal Threshold

| Métrica | Default (0.5) | Optimal (0.67) | Cambio |
|---------|---------------|----------------|--------|
| **Threshold** | 0.500 | 0.670 | +34% |
| **True Positives** | 334 | 16 | -95% |
| **False Positives** | 722 | 15 | -98% |
| **False Negatives** | 171 | 489 | +186% |
| **Precision** | 32% | 52% | +20pp |
| **Recall** | 66% | 3% | -63pp |
| **Total Cost** | $10,153.80 | $9,082.20 | -11% |
| **Net Savings** | -$1,063.80 | +$7.80 | +101% |

---

## Hallazgos Clave

### 1. Trade-off Fundamental

El optimizador enfrenta un dilema:
- **Threshold bajo (0.5):** Detecta más devoluciones pero genera muchos FP → ROI negativo
- **Threshold alto (0.67):** Casi no predice devoluciones pero evita FP costosos → ROI ~0

### 2. Modelo Base Insuficiente

El problema no es solo el threshold, sino la **calidad del modelo base**:
- Con threshold=0.5: Precision=32% significa que 68% de las intervenciones son innecesarias
- El modelo no discrimina bien entre devoluciones y no-devoluciones

### 3. Punto de Inflexión

El threshold óptimo (0.67) es tan conservador porque:
```
Para que una intervención valga la pena:
$3 < P(return) × $18 × 35%
P(return) > 47.6%
```

El modelo necesitaría predecir probabilidades > 67% para que valga la pena intervenir, pero pocas órdenes llegan a ese nivel de confianza.

---

## Conclusiones

### ¿Qué funcionó?

✅ **class_weight='balanced'** eliminó el problema de recall=0%
✅ **Threshold optimization** encontró el punto de máximo ROI
✅ El modelo ahora genera valor positivo (+$7.80 vs -$1,063)

### ¿Qué NO funcionó?

❌ El modelo base tiene **precision muy baja** (32%)
❌ ROI positivo pero prácticamente cero ($0.004/cliente)
❌ Solo detecta 3% de devoluciones con threshold óptimo

### ¿Por qué?

El modelo logístico simple con features básicas **no captura bien los patrones** de devolución. Necesita:

1. **Feature engineering:**
   - Interacciones (previous_returns × product_category)
   - Ratios (price/rating)
   - Features binarias (impulse_buy, problematic_customer)

2. **Modelos más complejos:**
   - Random Forest o XGBoost para capturar no-linealidades
   - Modelos específicos por categoría

3. **Más datos:**
   - Posiblemente faltan features importantes
   - Historial de compras más detallado
   - Información de reviews/productos

---

## Recomendación

**NO DEPLOYAR** este modelo en su estado actual.

**Razón:**
- ROI de $7.80 sobre 2,000 clientes = $0.004/cliente
- Escalado a 100,000 clientes/mes = $390/mes de ahorro
- No justifica el esfuerzo de deployment y mantenimiento

**Next Steps para Parte 3:**
1. Feature engineering agresivo
2. Probar XGBoost con scale_pos_weight
3. Análisis por categoría (Fashion vs Electronics vs Home_Decor)
4. Cross-validation para validar mejoras

**Objetivo:** Lograr recall > 50% y precision > 50% simultáneamente.
