# Modelo anterior: v7, época 200 (respaldo)

Es el modelo que funcionó en el ensayo del 2026-11-23: 9 de 14 intentos llegaron y se detuvieron solos.
- **Origen:** `visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300/checkpoints/epoch_200`.
- **Ficha:** `MODEL_CARD.md`.

Se conserva para comparar o para volver atrás sin copiar archivos:
- `docker-compose.yml` monta esta carpeta en `/ros_ws/model_v7` (solo lectura);
- en los dos flujos de ensayo se elige con `MODEL_DIR=/ros_ws/model_v7`.

Los pesos (`model.safetensors`) no van en git. En la Jetson se copian desde `deploy/jetson/model/` antes de poner ahí
el modelo nuevo; los pasos están en `deploy/jetson/README.md`. Verificación: `sha256sum -c SHA256SUMS`.
