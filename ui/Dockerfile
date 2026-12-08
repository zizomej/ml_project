# Serveur web très léger (environ 20 Mo) pour l'interface de test
FROM nginx:alpine

LABEL description="Interface web de test de l'API Customer Churn (MLOps - ESPRIT)"

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/index.html

EXPOSE 80
