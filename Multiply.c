#include <stdio.h>
#include <stdlib.h>
#include <gmp.h>
#include <time.h>

void multiply_large_numbers(mpz_t a, mpz_t b, mpz_t result) {
    mpz_mul(result, a, b);
}

int main() {
    int nb_runs = 500;
    
    // 1. Ouverture (ou création) du fichier CSV en mode écriture ("w")
    FILE *fichier_csv = fopen("mesures_wcet.csv", "w");
    if (fichier_csv == NULL) {
        printf("Erreur : Impossible de créer le fichier CSV.\n");
        return 1;
    }

    // 2. Écriture de l'en-tête du CSV
    fprintf(fichier_csv, "Iteration,Execution_Time_ms\n");

    // Initialisation des variables GMP
    mpz_t a, b, result;
    mpz_inits(a, b, result, NULL);
    
    gmp_randstate_t state;
    gmp_randinit_default(state);
    gmp_randseed_ui(state, time(NULL));

    printf("Lancement de %d multiplications...\n", nb_runs);

    // 3. Boucle des 500 exécutions
    for (int i = 1; i <= nb_runs; i++) {
        
        // Génération des nombres (1 million de bits)
        mpz_urandomb(a, state, 1000000); 
        mpz_urandomb(b, state, 1000000);

        // --- Début du chronométrage ---
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);

        multiply_large_numbers(a, b, result);

        // --- Fin du chronométrage ---
        clock_gettime(CLOCK_MONOTONIC, &end);

        // Calcul du temps en millisecondes
        double time_taken = (end.tv_sec - start.tv_sec) * 1e3;
        time_taken += (end.tv_nsec - start.tv_nsec) * 1e-6;

        // 4. Écriture de la ligne dans le fichier CSV
        fprintf(fichier_csv, "%d,%f\n", i, time_taken);
        
        // Petit affichage dans la console tous les 100 runs pour voir que ça avance
        if (i % 100 == 0) {
            printf("Progression : %d / %d\n", i, nb_runs);
        }
    }

    // 5. Fermeture propre du fichier et nettoyage de la mémoire
    fclose(fichier_csv);
    mpz_clears(a, b, result, NULL);
    gmp_randclear(state);
    
    printf("\nTermine ! Les donnees ont ete sauvegardees dans 'mesures_wcet.csv'.\n");
    return 0;
}