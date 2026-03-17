#!/bin/bash
# Generate self-signed TLS certificates for development
# 
# Generates:
#   ca.pem / ca.key       — Certificate Authority
#   server.pem / server.key — Server certificate signed by CA
#
# Usage:
#   cd certificates/
#   bash generate_certs.sh

set -e

CERT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Generating certificates in: $CERT_DIR"

# Generate CA key and certificate
echo "[1/3] Generating Certificate Authority..."
openssl req -x509 -newkey rsa:4096 -days 365 -nodes \
    -keyout "$CERT_DIR/ca.key" \
    -out "$CERT_DIR/ca.pem" \
    -subj "/CN=FedHealth-CA/O=FedHealth/C=IN"

# Generate server key and CSR
echo "[2/3] Generating server certificate..."
openssl req -newkey rsa:4096 -nodes \
    -keyout "$CERT_DIR/server.key" \
    -out "$CERT_DIR/server.csr" \
    -subj "/CN=localhost/O=FedHealth/C=IN"

# Sign server certificate with CA
echo "[3/3] Signing server certificate with CA..."
openssl x509 -req \
    -in "$CERT_DIR/server.csr" \
    -CA "$CERT_DIR/ca.pem" \
    -CAkey "$CERT_DIR/ca.key" \
    -CAcreateserial \
    -out "$CERT_DIR/server.pem" \
    -days 365

# Clean up CSR
rm -f "$CERT_DIR/server.csr" "$CERT_DIR/ca.srl"

echo ""
echo "Certificates generated successfully!"
echo "  CA Certificate:     $CERT_DIR/ca.pem"
echo "  CA Private Key:     $CERT_DIR/ca.key"
echo "  Server Certificate: $CERT_DIR/server.pem"  
echo "  Server Private Key: $CERT_DIR/server.key"
echo ""
echo "To enable TLS, set 'tls.enabled: true' in config.yaml"
