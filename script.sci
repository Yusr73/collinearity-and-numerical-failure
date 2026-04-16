// ============================================================
// Partie 5 – Expérience originale : redondance parfaite
// ============================================================

clear; clf;

// ------------------------------------------------------------
// 1. Génération de la matrice A
// ------------------------------------------------------------
disp('========================================');
disp('ETAPE 1 : GENERATION DE LA MATRICE A');
disp('========================================');

n = 100; p = 10; rho = 0.8;
A_tilde = rand(n, p);
for j = 2:p
    A_tilde(:,j) = rho * A_tilde(:,j-1) + sqrt(1 - rho^2) * rand(n,1);
end
mu = (0:p-1)*10 + 10;
s = linspace(1, 1000, p);
A = zeros(n, p);
for j = 1:p
    A(:,j) = sqrt(s(j)) * A_tilde(:,j) + mu(j);
end

beta_exact = [0.628; -0.630; 1.602; -0.555; 0.199; 1.717; -0.006; -0.536; -0.183; 0.759];
y = A * beta_exact + 0.1 * rand(n,1);

disp('Matrice A : 100 lignes, 10 colonnes');
disp(' ');

epsilon = 1e-10;
lambda = 1e-6;

// ============================================================
// FONCTION : supprimer la colonne redondante par test de rang
// ============================================================
function [A_corrigee, col_supprimee] = supprimer_redondance(A_mat)
    rang_complet = rank(A_mat);
    col_supprimee = [];
    for k = 1:size(A_mat,2)
        A_test = A_mat;
        A_test(:,k) = [];
        if rank(A_test) == rang_complet then
            col_supprimee = k;
            break;
        end
    end
    if col_supprimee == [] then
        disp('  Aucune redondance detectee');
        A_corrigee = A_mat;
    else
        disp('  Colonne redondante detectee : ' + string(col_supprimee));
        A_corrigee = A_mat;
        A_corrigee(:, col_supprimee) = [];
    end
endfunction

// ============================================================
// EXPERIENCE 1 : COLONNE OPPOSEE (-1)
// ============================================================
disp('========================================');
disp('EXPERIENCE 1 : AJOUT D UNE COLONNE OPPOSEE');
disp('========================================');

A_aug = [A, -A(:,1)];
beta_exact_aug = [beta_exact; 0];
disp('Nouvelle matrice A_aug : 100 lignes, 11 colonnes');
disp(' ');

// COMPARAISON QR vs EQUATIONS NORMALES
disp('--- COMPARAISON QR vs EQUATIONS NORMALES ---');

beta_norm = (A_aug' * A_aug) \ (A_aug' * y);
err_norm = norm(beta_norm - beta_exact_aug);
disp('Erreur (normales) : ' + string(err_norm));

[Q, R] = qr(A_aug, 0);
beta_qr = R \ (Q' * y);
err_qr = norm(beta_qr - beta_exact_aug);
disp('Erreur (QR) : ' + string(err_qr));

A_bruitee = A_aug + epsilon * rand(n, 11);
beta_norm_bruit = (A_bruitee' * A_bruitee) \ (A_bruitee' * y);
variation_norm = norm(beta_norm_bruit - beta_norm);
disp('Variation (normales) : ' + string(variation_norm));

[Qb, Rb] = qr(A_bruitee, 0);
beta_qr_bruit = Rb \ (Qb' * y);
variation_qr = norm(beta_qr_bruit - beta_qr);
disp('Variation (QR) : ' + string(variation_qr));

if variation_qr > 1e6 then
    disp('=> QR est TRES INSTABLE');
end
disp(' ');

// DETECTION PAR CORRELATION
disp('--- DETECTION DE LA REDONDANCE ---');
A_centree = A_aug - ones(n,1) * mean(A_aug, 'r');
Cov = (A_centree' * A_centree) / (n - 1);
sigma = sqrt(diag(Cov));
C = Cov ./ (sigma * sigma');
for i = 1:11
    for j = i+1:11
        if abs(C(i,j)) > 0.9999 then
            disp('  Redondance parfaite entre colonne ' + string(i) + ' et ' + string(j));
            col_red = j;
        end
    end
end
disp(' ');

// SOLUTION 1 : SUPPRESSION
disp('--- SOLUTION 1 : SUPPRESSION ---');
A_supp = A_aug;
A_supp(:, col_red) = [];
beta_supp = (A_supp' * A_supp) \ (A_supp' * y);
err_supp = norm(beta_supp - beta_exact);
disp('Erreur (suppression) : ' + string(err_supp));
A_supp_bruitee = A_supp + epsilon * rand(n, 10);
beta_supp_bruit = (A_supp_bruitee' * A_supp_bruitee) \ (A_supp_bruitee' * y);
variation_supp = norm(beta_supp_bruit - beta_supp);
disp('Variation (suppression) : ' + string(variation_supp));
disp(' ');

// SOLUTION 2 : RIDGE
disp('--- SOLUTION 2 : RIDGE (lambda=1e-6) ---');
beta_ridge = (A_aug' * A_aug + lambda * eye(11)) \ (A_aug' * y);
err_ridge = norm(beta_ridge - beta_exact_aug);
disp('Erreur (ridge) : ' + string(err_ridge));
beta_ridge_bruit = (A_bruitee' * A_bruitee + lambda * eye(11)) \ (A_bruitee' * y);
variation_ridge = norm(beta_ridge_bruit - beta_ridge);
disp('Variation (ridge) : ' + string(variation_ridge));
disp(' ');

// ============================================================
// EXPERIENCE 2 : COMBINAISON LINEAIRE
// ============================================================
disp('========================================');
disp('EXPERIENCE 2 : COMBINAISON LINEAIRE');
disp('colonne11 = colonne1 + 2*colonne3');
disp('========================================');

A_ext = [A, A(:,1) + 2*A(:,3)];
beta_exact_ext = [beta_exact; 0];

// COMPARAISON QR vs EQUATIONS NORMALES (avant correction)
disp('--- COMPARAISON QR vs EQUATIONS NORMALES (avant correction) ---');

beta_norm_ext = (A_ext' * A_ext) \ (A_ext' * y);
err_norm_ext = norm(beta_norm_ext - beta_exact_ext);
disp('Erreur (normales) : ' + string(err_norm_ext));

[Q, R] = qr(A_ext, 0);
beta_qr_ext = R \ (Q' * y);
err_qr_ext = norm(beta_qr_ext - beta_exact_ext);
disp('Erreur (QR) : ' + string(err_qr_ext));

A_bruitee_ext = A_ext + epsilon * rand(n, 11);
beta_norm_bruit_ext = (A_bruitee_ext' * A_bruitee_ext) \ (A_bruitee_ext' * y);
variation_norm_ext = norm(beta_norm_bruit_ext - beta_norm_ext);
disp('Variation (normales) : ' + string(variation_norm_ext));

[Qb, Rb] = qr(A_bruitee_ext, 0);
beta_qr_bruit_ext = Rb \ (Qb' * y);
variation_qr_ext = norm(beta_qr_bruit_ext - beta_qr_ext);
disp('Variation (QR) : ' + string(variation_qr_ext));

if variation_qr_ext > 1e6 then
    disp('=> QR est TRES INSTABLE');
end
if variation_norm_ext < 1e-8 then
    disp('=> Equations normales STABLES');
end
disp(' ');

// DETECTION DE LA REDONDANCE
disp('--- DETECTION DE LA REDONDANCE ---');
[A_ext_corrigee, col_red_ext] = supprimer_redondance(A_ext);
disp(' ');

// ============================================================
// SOLUTION 1 : SUPPRESSION BASEE SUR LE VIF
// ============================================================
// VIF = 1 / (1 - R^2) où R^2 est le coefficient de détermination
// d'une régression de la colonne j contre toutes les autres
// ============================================================

disp('--- SOLUTION 1 : SUPPRESSION PAR VIF ---');

// Calcul du VIF pour chaque colonne
function vif = calculer_vif(A, j)
    // A : matrice
    // j : indice de la colonne à tester
    X = A;
    y_col = X(:, j);           // colonne à expliquer
    X(:, j) = [];              // autres colonnes
    // Régression linéaire : y_col = X * beta
    beta = (X' * X) \ (X' * y_col);
    y_pred = X * beta;
    residus = y_col - y_pred;
    R2 = 1 - (norm(residus)^2) / (norm(y_col - mean(y_col))^2);
    vif = 1 / (1 - R2);
endfunction

// Calcul du VIF pour toutes les colonnes de A_ext
[n, p_ext] = size(A_ext);
vif_vals = zeros(p_ext, 1);
disp('VIF pour chaque colonne :');
for j = 1:p_ext
    vif_vals(j) = calculer_vif(A_ext, j);
    disp('  VIF(colonne ' + string(j) + ') = ' + string(vif_vals(j)));
end
disp(' ');

// Détection de la colonne avec le VIF le plus élevé
[vif_max, col_a_supprimer] = max(vif_vals);
disp('Colonne avec VIF le plus eleve : ' + string(col_a_supprimer));
disp('VIF max = ' + string(vif_max));
disp(' ');

// Suppression de la colonne identifiée
A_ext_corrigee = A_ext;
A_ext_corrigee(:, col_a_supprimer) = [];

// Équations normales après suppression
beta_ext_supp_norm = (A_ext_corrigee' * A_ext_corrigee) \ (A_ext_corrigee' * y);
err_ext_supp_norm = norm(beta_ext_supp_norm - beta_exact);
disp('Erreur (normales apres suppression) : ' + string(err_ext_supp_norm));

// QR après suppression
[Q_supp, R_supp] = qr(A_ext_corrigee, 0);
beta_ext_supp_qr = R_supp \ (Q_supp' * y);
err_ext_supp_qr = norm(beta_ext_supp_qr - beta_exact);
disp('Erreur (QR apres suppression) : ' + string(err_ext_supp_qr));

// Test de stabilité
epsilon = 1e-10;
A_ext_supp_bruitee = A_ext_corrigee + epsilon * rand(n, size(A_ext_corrigee,2));

// Normales
beta_ext_supp_norm_bruit = (A_ext_supp_bruitee' * A_ext_supp_bruitee) \ (A_ext_supp_bruitee' * y);
variation_ext_supp_norm = norm(beta_ext_supp_norm_bruit - beta_ext_supp_norm);
disp('Variation (normales apres suppression) : ' + string(variation_ext_supp_norm));

// QR
[Qb_supp, Rb_supp] = qr(A_ext_supp_bruitee, 0);
beta_ext_supp_qr_bruit = Rb_supp \ (Qb_supp' * y);
variation_ext_supp_qr = norm(beta_ext_supp_qr_bruit - beta_ext_supp_qr);
disp('Variation (QR apres suppression) : ' + string(variation_ext_supp_qr));
disp(' ');

// SOLUTION 2 : RIDGE
disp('--- SOLUTION 2 : RIDGE (lambda=1e-6) ---');
beta_ext_ridge = (A_ext' * A_ext + lambda * eye(11)) \ (A_ext' * y);
err_ext_ridge = norm(beta_ext_ridge - beta_exact_ext);
disp('Erreur (ridge) : ' + string(err_ext_ridge));
beta_ext_ridge_bruit = (A_bruitee_ext' * A_bruitee_ext + lambda * eye(11)) \ (A_bruitee_ext' * y);
variation_ext_ridge = norm(beta_ext_ridge_bruit - beta_ext_ridge);
disp('Variation (ridge) : ' + string(variation_ext_ridge));
disp(' ');

