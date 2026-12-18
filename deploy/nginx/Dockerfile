FROM nginx:stable-alpine
RUN apk add --no-cache apache2-utils
COPY default.conf /etc/nginx/conf.d/default.conf
COPY auth.sh /docker-entrypoint.d/40-auth.sh
RUN chmod 755 /docker-entrypoint.d/40-auth.sh
EXPOSE 8080
