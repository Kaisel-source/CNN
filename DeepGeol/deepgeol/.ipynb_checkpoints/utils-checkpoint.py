import torch
import numpy as np
from tqdm import tqdm
import os
import gc
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

class Utils:

    @staticmethod
    def train_one_epoch(dataloader, model, loss_fn, optimizer, device):
        '''
        Effectue un entraînement d'une époque sur l'intégralité des données.
        Calcule les prédictions, mesure l'erreur, et met à jour les poids du réseau via backward.
        
        :param dataloader: Le DataLoader PyTorch contenant les données de train.
        :param model: Le modèle à entraîner.
        :param loss_fn: La fonction de loss évaluant l'erreur entre les prédictions et le résultat attendu.
        :param optimizer: L'algorithme d'optimisation.
        :param device: L'appareil de calcul.
        :return: (float) La valeur moyenne de la loss de l'époque.
        '''
        model.train()
        running_loss = 0.0

        for data, label in dataloader:
            data = data.to(device)
            label = label.float().to(device)

            optimizer.zero_grad()
            pred = model(data)

            # Remet la prédiction a la bonne dimension par rapport au label
            if pred.shape != label.shape:
                pred = torch.nn.functional.interpolate(
                    pred,
                    size=(label.shape[2], label.shape[3]),
                    mode='bilinear',
                    align_corners=False
                )

            # Backward
            loss = loss_fn(pred, label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        return running_loss / len(dataloader) if len(dataloader) > 0 else 0.0


    @staticmethod
    def evaluate_and_find_threshold(model, dataloader, device, metric_fn, model_name="Model", verbose=False):
        '''
        Identifie et retourne le meilleur seuil (threshold) qui permet de catégoriser nos données (pixels).
        Teste différentes valeurs (de 0.0 à 0.85) sur le jeu de validation.
        
        :param model: Le modèle pour lequel on doit identifier le threshold.
        :param dataloader: Le DataLoader PyTorch contenant les données d'eval.
        :param device: L'appareil de calcul .
        :param metric_fn: La fonction d'évaluation pour mesurer les metriques de performances.
        :param model_name: (str) Le nom du modèle, utilisé pour l'affichage.
        :param verbose: (bool) Permet d'activer l'affichage détaillé (barre tqdm et affichage du seuil) lors de l'exécution.
        :return: (float) Le seuil optimal (entre 0.0 et 0.85) qui offre la meilleure qualité de prédiction.
        '''
        model.eval()
        all_probs = []
        all_labels = []

        with torch.no_grad(): #Evite de calculer les gradiens pour gagner du temps
            for data, label in tqdm(dataloader, desc=f"Validation - {model_name}", disable=not verbose):
                data = data.to(device)
                output = model(data).cpu().numpy()

                all_probs.append(output)
                all_labels.append(label.numpy())

        if len(all_probs) == 0: # Threshold par defaut si on a pas de probs
            return 0.5

        all_probs = np.concatenate(all_probs, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        thresholds = np.linspace(0.0, 0.85, 101)
        best = {"thr": 0.5, "quality": -1}

        # Cherche le meilleur seuil en essayant de maximiser la qualitée
        for thr in thresholds: 
            pred = (all_probs > thr).astype(np.float32)
            _, quality, _ = metric_fn(pred, all_labels)

            if quality > best["quality"]:
                best["thr"] = thr
                best["quality"] = quality
                
        if verbose:
            print(f"[{model_name}] Best threshold: {best['thr']:.3f} | Quality: {best['quality']:.2f}")
            
        return best["thr"]


    @staticmethod
    def test_model(model, dataloader, best_thr, device, metric_fn, model_name="Model", verbose=False):
        '''
        Permet de tester et d'évaluer le modèle sur des données de test.
        
        :param model: Le modèle  à évaluer.
        :param dataloader: Le DataLoader contenant les données de test .
        :param best_thr: (float) Le threshold optimal pour les prédictions.
        :param device: L'appareil de calcul .
        :param metric_fn: La fonction calculant les métriques sur les prédictions face aux attentes réel.
        :param model_name: (str) Le nom du modèle.
        :param verbose: (bool) Affiche une barre de progression (tqdm) pendant l'evaluation et le score final de qualité.
        :return: (float) Le score de qualité obtenu sur l'ensemble des données de test.
        '''
        model.eval()
        all_probs = []
        all_labels = []

        with torch.no_grad(): #Evite de calculer les gradiens pour gagner du temps
            for data, label in tqdm(dataloader, desc=f"Test - {model_name}", disable=not verbose):
                data = data.to(device)
                output = model(data).cpu().numpy()

                all_probs.append(output)
                all_labels.append(label.numpy())

        if len(all_probs) == 0:
            return 0.0

        all_probs = np.concatenate(all_probs, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        # Test de qualité entre nos prédictions et le meilleurs threshold pour evaluer le modele
        preds = (all_probs > best_thr).astype(np.float32)
        accuracy, quality, recall = metric_fn(preds, all_labels)
        
        if verbose:
            print(f"[{model_name}] TEST -> Quality: {quality:.2f}")
            
        return quality

    
    @staticmethod
    def run_unet_training(
        model,
        train_loader,
        val_loader,
        test_loader,
        optimizer,
        loss_fn,
        device,
        metric_fn,
        epochs=50,
        model_name="UNet",
        save_dir="checkpoints",
        save_every=10,
        scheduler=None,
        visualize=True,
        verbose=False,
        export=False,
        export_dir=None,
        save=True
    ):
        '''
        Effectue une session d'entraînement complète d'un modèle .
        
        :param model: Le modèle à entraîner.
        :param train_loader: Le DataLoadercontenant les données de train.
        :param val_loader: Le DataLoader contenant les données de validation.
        :param test_loader: Le DataLoader contenant les données de test.
        :param optimizer: L'algorithme d'optimisation du modèle.
        :param loss_fn: La fonction de loss utilisée pour calculer l'erreur.
        :param device: L'appareil de calcul .
        :param metric_fn: La fonction calculant les métriques de performance.
        :param epochs: (int) Définit le nombre total d'époques d'entraînement.
        :param model_name: (str) Nom attribué au modèle pour nommer les fichiers de sauvegarde (.pth) et les graphiques.
        :param save_dir: (str) Définit le dossier cible pour la sauvegarde des checkpoints du modèle.
        :param save_every: (int) Définit la fréquence en nombre d'époques des sauvegardes régulières du modèle.
        :param scheduler: (Optionnel) Planificateur pour ajuster le taux d'apprentissage dynamiquement.
        :param visualize: (bool) Active l'affichage des graphiques de la fonction de perte en fin d'entraînement.
        :param verbose: (bool) Active l'affichage détaillé (barre de chargement tqdm, logs d'époques) dans la console.
        :param export: (bool) Active l'exportation des graphiques de la fonction de perte.
        :param export_dir: (str, optionnel) Définit le dossier cible pour l'exportation des graphiques.
        :param save: (bool) Permet de definir si on sauvegarde ou non le modele.
        :return: (dict) Un dictionnaire contenant l'historique des pertes, le meilleur seuil, la qualité sur le jeu de test et la meilleure perte.
        '''
        if save:
            os.makedirs(save_dir, exist_ok=True)
        
        if export_dir is None:
            export_dir = os.path.join("export", model_name)
        if export:
            os.makedirs(export_dir, exist_ok=True)

        best_loss = float('inf')
        losses = [] 
        start_epoch = 0
        loss = 0.0
        ep = 0

        # === Chargement du checkpoint ===
        checkpoint_path = None
        highest_epoch = -1
        
        if save and os.path.exists(save_dir):
            for f in os.listdir(save_dir):
                # On cherche les fichiers qui correspondent au pattern "NomDuModele_epoch_X.pth"
                if f.startswith(f"{model_name}_epoch_") and f.endswith(".pth"):
                    try:
                        ep_num_str = f.replace(f"{model_name}_epoch_", "").replace(".pth", "")
                        ep_num = int(ep_num_str)
                        if ep_num > highest_epoch:
                            highest_epoch = ep_num
                            checkpoint_path = os.path.join(save_dir, f)
                    except ValueError:
                        continue
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if scheduler and checkpoint["scheduler_state"]:
                scheduler.load_state_dict(checkpoint["scheduler_state"])
            
            start_epoch = checkpoint["epoch"] + 1
            best_loss = checkpoint.get("best_loss", best_loss)
            
            losses = checkpoint.get("losses_history", []) 
            
            if verbose:
                print(f"Reprise depuis epoch {start_epoch} (Fichier : {os.path.basename(checkpoint_path)})")

        # === Entrainement ===
        pbar = tqdm(range(start_epoch, epochs), desc=f"Training [{model_name}]", disable=not verbose)
        
        for ep in pbar:
            loss = Utils.train_one_epoch(train_loader, model, loss_fn, optimizer, device)
            losses.append(loss)
            
            pbar.set_postfix({"Loss": f"{loss:.4f}"})

            if scheduler:
                scheduler.step()

            if loss < best_loss:
                best_loss = loss
                if(save):
                    torch.save(model.state_dict(), os.path.join(save_dir, f"best_{model_name}.pth"))

            # === Sauvegarde ===
            if save and ((ep + 1) % save_every == 0):
                torch.save({
                    "epoch": ep,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler else None,
                    "loss": loss,
                    "best_loss": best_loss,
                    "losses_history": losses
                }, os.path.join(save_dir, f"{model_name}_epoch_{ep+1}.pth"))

        
        # === Visualisation ===
        if visualize or export:
            plt.figure()
            plt.plot(losses)
            plt.title(f"Training Loss - {model_name}")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            
            if export:
                loss_plot_path = os.path.join(export_dir, f"{model_name}_loss.png")
                plt.savefig(loss_plot_path, bbox_inches='tight')
                if verbose and not visualize:
                    print(f"Courbe de Loss sauvegardée dans : {loss_plot_path}")
            
            if visualize:
                plt.show()
            else:
                plt.close()
                
        # === Sauvegarde ===
        if(save): 
            final_checkpoint_path = os.path.join(save_dir, f"{model_name}_epoch_{epochs}.pth")
            torch.save({
                "epoch": epochs - 1 if epochs > 0 else 0, 
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler else None,
                "loss": loss,
                "best_loss": best_loss,
                "losses_history": losses
            }, final_checkpoint_path)
            
            
            best_model_path = os.path.join(save_dir, f"best_{model_name}.pth")
            if os.path.exists(best_model_path):
                model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=False))

        best_thr = Utils.evaluate_and_find_threshold(model, val_loader, device, metric_fn, model_name, verbose)
        test_quality = Utils.test_model(model, test_loader, best_thr, device, metric_fn, model_name, verbose)

        return {
            "losses": losses,
            "best_threshold": best_thr,
            "test_quality": test_quality,
            "best_loss": best_loss
        }


    @staticmethod
    def run_grid_search(configs,
                        UNetClass,
                        train_loader,
                        val_loader,
                        test_loader,
                        loss_fn,
                        device,
                        metric_fn,
                        epochs=50,
                        verbose=False,
                        export=False,
                        save_dir="checkpoints",
                        export_dir=None,
                        save=True): 
        '''
        Effectue une recherche Grid Search sur le modèle UNet pour trouver la configuration optimale.
        Entraîne, évalue et sauvegarde automatiquement chaque modèle testé.
        
        :param configs: (list[dict]) Liste des configurations à tester.
        :param UNetClass: (class) La référence de la classe du modèle à instancier.
        :param train_loader: Le DataLoadercontenant les données de train.
        :param val_loader: Le DataLoader contenant les données de validation.
        :param test_loader: Le DataLoader contenant les données de test.
        :param loss_fn: La fonction de loss utilisée pour calculer l'erreur.
        :param device: L'appareil de calcul .
        :param metric_fn: La fonction calculant les métriques de performance.
        :param epochs: (int) Le nombre d'époques d'entraînement pour chaque configuration testée.
        :param verbose: (bool) Active l'affichage détaillé (barre de chargement tqdm, logs d'époques) dans la console.
        :param export: (bool) Active l'exportation des graphiques de la fonction de perte.
        :param export_dir: (str, optionnel) Définit le dossier cible pour l'exportation des graphiques.
        :param save_dir: (str) Le dossier où sauvegarder les fichiers .pth des modèles et le checkpoint global du Grid Search.
        :param save: (bool) Permet de definir si on sauvegarde ou non le modele entrainé.
        :return: (list[dict]) Une liste contenant les résultats (configuration, qualité de test, meilleure loss) pour chaque modèle testé.
        '''
        os.makedirs(save_dir, exist_ok=True)
        gs_checkpoint_path = os.path.join(save_dir, "grid_search_checkpoint.pth")
        
        results = []
        completed_configs = set()

        # === REPRISE DU GRID SEARCH ===
        if os.path.exists(gs_checkpoint_path):
            checkpoint = torch.load(gs_checkpoint_path, map_location=device, weights_only=False)
            results = checkpoint.get("results", [])

            # Obtention des configuration deja effectué
            for res in results:
                c = res["config"]
                c_name = f"KS={c['kernel_size']} | Att={c['attention']} | BN={c['batch_norm']} | Drop={c['dropout']} | Hidden={c['hidden_channels']}"
                completed_configs.add(c_name)
            
            if verbose and len(completed_configs) > 0:
                print(f"Reprise du Grid Search : {len(completed_configs)} configurations déjà terminées.")

        for i, config in enumerate(configs):
            config_name = f"KS={config['kernel_size']} | Att={config['attention']} | BN={config['batch_norm']} | Drop={config['dropout']} | Hidden={config['hidden_channels']}"
            
            # Ignore les configurations déjà traiter
            if config_name in completed_configs:
                if verbose:
                    print(f"[{i+1}/{len(configs)}]Ignoré (déjà entraîné) : {config_name}")
                continue
                
            if verbose:
                print(f"\n[{i+1}/{len(configs)}]Évaluation : {config_name}")

            # === Preparation et entrainement de la config ===
            model = UNetClass(**config).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
            
            safe_model_name = config_name.replace(" | ", "_").replace("=", "").replace(" ", "").replace("[", "").replace("]", "").replace(",", "-")

            res = Utils.run_unet_training(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=device,
                metric_fn=metric_fn,
                epochs=epochs,
                model_name=safe_model_name,
                scheduler=scheduler,
                visualize=False,
                verbose=verbose,
                export=export,
                export_dir=export_dir,
                save=save
            )

            # On enregistre le résultat
            results.append({
                "config": config,
                "quality": res["test_quality"],
                "loss": res["best_loss"]
            })
            
            completed_configs.add(config_name)

            torch.save({
                "results": results
            }, gs_checkpoint_path)

            # Vider le cache pour conserver la memoire
            del model
            del optimizer
            del scheduler
            gc.collect()
            torch.cuda.empty_cache()

        if verbose:
            print("\nGrid Search terminé avec succès !")

        return results


    # === Analyse et visualisation ===
    @staticmethod
    def analyze_and_visualize_results(model, 
                                      dataloader,
                                      device,
                                      model_name="Model",
                                      threshold=0.5,
                                      max_displays=5,
                                      verbose=False,
                                      export=False,
                                      visualize=True,
                                      checkpoint_path=None):
        """
        Génère les prédictions, affiche des statistiques, et visualise/exporte les résultats.
        
        :param model: Le modèle à évaluer.
        :param dataloader: Le DataLoader contenant les données à analyser.
        :param device: L'appareil de calcul .
        :param model_name: (str) Le nom du modèle, utilisé pour le titre des graphiques et le nom du dossier d'export.
        :param threshold: (float) Le seuil de probabilité pour le masque binaire.
        :param max_displays: (int) Le nombre maximum d'images à générer.
        :param verbose: (bool) Affiche une barre de progression et des statistiques détaillées dans la console.
        :param export: (bool) Sauvegarde les grilles de prédictions sous forme d'images (.png) dans un dossier spécifique.
        :param visualize: (bool) Affiche les images.
        :param checkpoint_path: (str, optionnel) Chemin vers un fichier '.pth'.
        """
        # === Chargement d'un modele sauvegarder ===
        if checkpoint_path is not None:
            if os.path.exists(checkpoint_path):
                if verbose:
                    print(f"Chargement des poids depuis : {checkpoint_path}")
                model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
            else:
                print(f"Fichier '{checkpoint_path}' est introuvable.")
        model.eval()
        
        export_dir = os.path.join("export", model_name)
        
        if export:
            os.makedirs(export_dir, exist_ok=True)

        all_data = []
        all_probs = []
        all_labels = []
        
        if verbose:
            print("Récupération des données et génération des prédictions")
            
        with torch.no_grad(): # On désactive le gradient car on evalue
            for data, label in tqdm(dataloader, desc="Analyse", disable=not verbose):
                data = data.to(device)
                output = model(data)

                # On remet tout a la meme shape
                if output.shape != label.shape:
                    output = torch.nn.functional.interpolate(
                        output, 
                        size=(label.shape[2], label.shape[3]), 
                        mode='bilinear', 
                        align_corners=False
                    )
                # Transfert du GPU vers CPU pour traitement
                all_data.append(data.cpu().numpy())
                all_probs.append(output.cpu().numpy())
                all_labels.append(label.numpy())

        all_data = np.concatenate(all_data, axis=0)
        all_probs = np.concatenate(all_probs, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_preds = (all_probs > threshold).astype(np.float32)

        if verbose:
            print("\n--- Statistiques Globales ---")
            print(f"prob min: {all_probs.min():.4f}") # Plus petite probabilité d'être la cible sur l'image
            print(f"prob max : {all_probs.max():.4f}") # Plus grande probabilité que le pixel soit cible sur l'image
            print(f"prob moy : {all_probs.mean():.4f}") # Estimation par le modèle de la surface de la cible
            print(f"Ratio pixel positif: {all_labels.mean():.6f}") # Ratio de pixel cible sur l'image
            print("---------------------------\n")

        # Identification des où le model à detecter quelque chose sur les images
        ind = []
        for i in range(len(all_preds)):
            if len(np.unique(all_preds[i])) >= 2:
                ind.append(i)
                
        if verbose:
            print(f"Nombre d'images avec des prédictions positives : {len(ind)}")

        # === Visualisation ===
        displayed = 0
        for i in ind:
            if displayed >= max_displays:
                if verbose:
                    print(f"\nAffichage/Export limité aux {max_displays} premières images.")
                break

            fig, ax = plt.subplots(2, 2, figsize=(10, 8))
            
            # Originale
            ax[0][0].imshow(all_data[i].squeeze(), cmap='gray')
            ax[0][0].set_title(f"Image originale (Index: {i})")
            ax[0][0].axis('off')

            # Label Réel
            ax[0][1].imshow(all_labels[i].squeeze(), cmap='gray')
            ax[0][1].set_title("Label réel")
            ax[0][1].axis('off')

            # Probabilités brutes
            ax[1][0].imshow(all_probs[i].squeeze(), cmap='viridis', vmin=0, vmax=1)
            ax[1][0].set_title("Prédictions (Probabilités)")
            ax[1][0].axis('off')

            # Prédictions 
            ax[1][1].imshow(all_data[i].squeeze(), cmap='gray')
            custom_cmap = LinearSegmentedColormap.from_list('tr_red', [(0,0,0,0), (1,0,0,1)], N=2)
            ax[1][1].imshow(all_preds[i].squeeze(), cmap=custom_cmap, alpha=0.5, vmin=0, vmax=1, interpolation='none')
            ax[1][1].set_title(f"Overlay Prédiction (Seuil = {threshold:.2f})")
            ax[1][1].axis('off')

            plt.tight_layout()
            
            if export:
                img_export_path = os.path.join(export_dir, f"prediction_idx_{i}.png")
                plt.savefig(img_export_path, bbox_inches='tight')
            
            if visualize:
                plt.show()
            else:
                plt.close()
                
            displayed += 1

    @staticmethod
    def visualize_sample(dataset, index, alpha=0.4):
        '''
        Affiche une image du dataset avec son masque réel.
        
        :param dataset: Le dataset contenant les paires (image, masque) d'entraînement, de validation ou de test.
        :param index: (int) L'index de l'échantillon (image et masque) à extraire  pour la visualisation.
        :param alpha: (float) Le niveau d'opacité (entre 0.0 et 1.0) du masque de réel lors de sa superposition sur l'image originale.
        '''
        image, mask = dataset[index]

        img_np = image.squeeze().numpy()
        mask_np = mask.squeeze().numpy()

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))

        ax[0].imshow(img_np, cmap='gray')
        ax[0].set_title("Image d'entrée")
        ax[0].axis('off')

        ax[1].imshow(mask_np, cmap='gray')
        ax[1].set_title("Masque (Réel)")
        ax[1].axis('off')

        ax[2].imshow(img_np, cmap='gray')
        
        masked_mask = np.ma.masked_where(mask_np == 0, mask_np)
        ax[2].imshow(masked_mask, cmap='jet', alpha=alpha, interpolation='none')
        ax[2].set_title("Overlay (Image + Masque)")
        ax[2].axis('off')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def visualize_prediction(model, dataset, index, device, threshold=0.5, alpha=0.4):
        '''
        Affiche l'image, l'attendu réel, et la prédiction du modèle.
        
        :param model: Le modèle utilisé pour générer la prédiction.
        :param dataset: Le dataset contenant les paires (image, masque) d'entraînement, de validation ou de test.
        :param index: (int) L'index de l'échantillon pour la visualisation.
        :param device: (str ou torch.device) L'appareil de calcul. 
        :param threshold: (float) Le seuil de probabilité (entre 0 et 1) à partir duquel un pixel prédit est considéré comme positif.
        :param alpha: (float) Le niveau d'opacité (entre 0.0 et 1.0) du masque de réel lors de sa superposition sur l'image originale.
        '''
        model.eval()
        image, mask = dataset[index]
        
        img_tensor = image.unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred = model(img_tensor)
            # On remet tout a la meme shape
            if pred.shape[2:] != mask.shape[1:]:
                pred = torch.nn.functional.interpolate(
                    pred, size=(mask.shape[1], mask.shape[2]), mode='bilinear', align_corners=False
                )
            pred_np = (pred.squeeze().cpu().numpy() > threshold).astype(np.float32)

        img_np = image.squeeze().numpy()
        mask_np = mask.squeeze().numpy()

        fig, ax = plt.subplots(1, 4, figsize=(16, 4))

        ax[0].imshow(img_np, cmap='gray')
        ax[0].set_title("Image d'entrée")
        ax[0].axis('off')

        ax[1].imshow(mask_np, cmap='gray')
        ax[1].set_title("Réel")
        ax[1].axis('off')

        ax[2].imshow(pred_np, cmap='gray')
        ax[2].set_title(f"Prédiction (thr={threshold})")
        ax[2].axis('off')

        ax[3].imshow(img_np, cmap='gray')
        masked_pred = np.ma.masked_where(pred_np == 0, pred_np)
        ax[3].imshow(masked_pred, cmap='jet', alpha=alpha, interpolation='none')
        ax[3].set_title("Overlay (Image + Prédiction)")
        ax[3].axis('off')

        plt.tight_layout()
        plt.show()