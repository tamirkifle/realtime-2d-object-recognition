/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch processing orchestration.
 * Coordinates complete automated workflow from training folder processing
 * through eigenspace building, testing, and confusion matrix generation.
 * Implements one-shot learning via embedding averaging across rotations.
 */

 #include "batch.h"
 #include "batch_training.h"
 #include "batch_testing.h"
 #include "batch_utils.h"
 #include "eigenspace.h"
 #include "evaluation.h"
 #include "confusion_matrix_gui.h"
 #include "gui.h"
 #include <iostream>
 #include <dirent.h>
 #include <algorithm>
 #include <map>
 
 int runBatchProcessing(const std::string &base_folder_path) {
   std::cout << "\n======================================" << std::endl;
   std::cout << "  BATCH PROCESSING MODE" << std::endl;
   std::cout << "======================================" << std::endl;
   std::cout << "Base folder: " << base_folder_path << std::endl;
   
   // Define input folder paths
   std::string train_folder = base_folder_path + "/train";
   std::string test_folder = base_folder_path + "/test";
   
   BatchProcessingResult result;
   
   // Step 1: Process training folder to build database and prepare embeddings
   int status = processTrainingFolder(train_folder, base_folder_path, result);
   if (status != 0 || !result.success) {
     showErrorDialog("Batch Processing Error",
                    "Failed to process training folder!",
                    "Check that train/ folder exists and contains images.");
     return -1;
   }
   
   // Define output file paths
   std::string database_path = result.database_path;
   std::string eigenspace_prefix = base_folder_path + "/eigenspace";
   std::string embedding_db_path = base_folder_path + "/embedding_db.yml";
   std::string evaluation_path = base_folder_path + "/evaluation_results.csv";
   
   // Step 2: Build eigenspace from prepared training images
   std::cout << "\n========== BUILDING EIGENSPACE ==========" << std::endl;
   
   std::vector<cv::Mat> training_images;
   
   // Load all prepared training images from train_images subdirectory
   std::string train_images_dir = base_folder_path + "/train_images";
   DIR *dir = opendir(train_images_dir.c_str());
   if (dir) {
     struct dirent *entry;
     std::vector<std::string> train_files;
     
     // Collect all training image filenames
     while ((entry = readdir(dir)) != nullptr) {
       std::string filename = entry->d_name;
       if (filename.find("train_") == 0 && filename.find(".jpg") != std::string::npos) {
         train_files.push_back(train_images_dir + "/" + filename);
       }
     }
     closedir(dir);
     
     // Sort for consistent processing order
     std::sort(train_files.begin(), train_files.end());
     
     std::cout << "Loading " << train_files.size() << " prepared training images..." << std::endl;
     
     // Load and prepare each image for eigenspace
     for (const auto &filepath : train_files) {
       cv::Mat img = cv::imread(filepath, cv::IMREAD_GRAYSCALE);
       if (!img.empty()) {
         // Images are already 64x64 and prepared, just flatten to vector
         img.convertTo(img, CV_32F);
         cv::Mat img_vector = img.reshape(1, 1);
         training_images.push_back(img_vector);
       }
     }
   }
   
   // Build eigenspace if sufficient training data
   if (training_images.size() >= 2) {
     EigenspaceData eigenspace;
     buildEigenspace(training_images, eigenspace, NUM_EIGENVALUES);
     saveEigenspace(eigenspace, eigenspace_prefix);
     
     // Step 3: Build one-shot embeddings with rotation averaging
     std::cout << "Building one-shot embeddings (averaging 4 rotations per label)..." << std::endl;
     std::vector<EmbeddingFeature> embedding_database;
     
     // Load rotated embedding images from train_images subdirectory
     std::string train_images_dir = base_folder_path + "/train_images";
     DIR *embed_dir = opendir(train_images_dir.c_str());
     if (embed_dir) {
       struct dirent *entry;
       std::vector<std::string> rotation_files;
       
       // Collect all rotated training images
       while ((entry = readdir(embed_dir)) != nullptr) {
         std::string filename = entry->d_name;
         if (filename.find("train_") == 0 && filename.find("_r") != std::string::npos && 
             filename.find(".jpg") != std::string::npos) {
           rotation_files.push_back(train_images_dir + "/" + filename);
         }
       }
       closedir(embed_dir);
       
       std::sort(rotation_files.begin(), rotation_files.end());
       
       // Group rotation files by base label for averaging
       std::map<std::string, std::vector<std::string>> label_to_rotation_files;
       
       for (const auto &filepath : rotation_files) {
         std::string filename = filepath.substr(filepath.find_last_of('/') + 1);
         
         size_t last_r_pos = filename.rfind("_r");
         if (last_r_pos == std::string::npos) continue;
         
         std::string label_with_number = filename.substr(6, last_r_pos - 6);
         std::string label = extractLabelFromFilename(label_with_number);
         
         label_to_rotation_files[label].push_back(filepath);
       }
       
       // Process each label: project all rotations and average embeddings
       for (const auto &label_pair : label_to_rotation_files) {
         const std::string &label = label_pair.first;
         const std::vector<std::string> &files = label_pair.second;
         
         std::vector<cv::Mat> rotation_embeddings;
         
         // Project each rotation into eigenspace
         for (const auto &filepath : files) {
           cv::Mat img = cv::imread(filepath, cv::IMREAD_GRAYSCALE);
           
           if (!img.empty()) {
             // Images are already 64x64 and prepared, just flatten and project
             img.convertTo(img, CV_32F);
             cv::Mat image_vector = img.reshape(1, 1);
             
             cv::Mat projection;
             projectIntoEigenspace(image_vector, eigenspace, projection);
             
             rotation_embeddings.push_back(projection);
           }
         }
         
         // Average embeddings to create single one-shot prototype
         if (!rotation_embeddings.empty()) {
           cv::Mat averaged_embedding = cv::Mat::zeros(1, rotation_embeddings[0].cols, CV_32F);
           
           for (const auto &emb : rotation_embeddings) {
             averaged_embedding += emb;
           }
           averaged_embedding /= static_cast<float>(rotation_embeddings.size());
           
           // Store single averaged embedding
           EmbeddingFeature ef;
           ef.label = label;
           ef.embedding = averaged_embedding.clone();
           embedding_database.push_back(ef);
           
           std::cout << "  Created one-shot embedding: " << label 
                     << " (averaged from " << rotation_embeddings.size() 
                     << " rotations)" << std::endl;
         }
       }
     }
     
     // Save embedding database
     saveEmbeddingDatabase(embedding_database, embedding_db_path);
     std::cout << "Eigenspace built with " << training_images.size() 
               << " images and " << embedding_database.size() 
               << " one-shot embeddings saved" << std::endl;
     
     // Display one-shot embedding statistics
     std::cout << "\nOne-shot embedding database contents:" << std::endl;
     std::map<std::string, int> embedding_counts;
     for (const auto &ef : embedding_database) {
       embedding_counts[ef.label]++;
     }
     for (const auto &pair : embedding_counts) {
       std::cout << "  " << pair.first << ": " << pair.second 
                 << " embedding (one-shot)" << std::endl;
     }
     
   } else {
     std::cout << "Skipping eigenspace (need at least 2 training images)" << std::endl;
   }
   
   std::cout << "====================================\n" << std::endl;
   
   // Step 4: Process test folder and generate evaluation results
   status = processTestFolder(test_folder, database_path, eigenspace_prefix,
                              embedding_db_path, evaluation_path, result);
   
   if (status != 0) {
     showErrorDialog("Batch Processing Error",
                    "Failed to process test folder!",
                    "Check that test/ folder exists and contains images.");
     return -1;
   }
   
   // Display summary statistics
   std::cout << "\n========== RESULTS SUMMARY ==========" << std::endl;
   std::cout << "Training samples: " << result.train_samples_processed << std::endl;
   std::cout << "Test samples: " << result.test_samples_processed << std::endl;
   std::cout << "Unique labels: " << result.unique_labels.size() << std::endl;
   std::cout << "Database: " << database_path << std::endl;
   std::cout << "Evaluations: " << evaluation_path << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   // Step 5: Generate and display confusion matrices
   std::vector<EvaluationResult> eval_results;
   loadEvaluationResults(evaluation_path, eval_results);
   
   if (!eval_results.empty()) {
     // Count results by classifier type
     std::map<ClassifierType, int> classifier_counts;
     for (const auto &er : eval_results) {
       classifier_counts[er.classifier]++;
     }
     
     // Print baseline confusion matrix to console
     if (classifier_counts[CLASSIFIER_BASELINE] > 0) {
       std::vector<std::vector<int>> baseline_matrix;
       buildConfusionMatrix(eval_results, result.unique_labels, 
                           baseline_matrix, CLASSIFIER_BASELINE);
       printConfusionMatrix(baseline_matrix, result.unique_labels, "BASELINE");
     }
     
     // Print eigenspace confusion matrix to console
     if (classifier_counts[CLASSIFIER_EIGENSPACE] > 0) {
       std::vector<std::vector<int>> eigenspace_matrix;
       buildConfusionMatrix(eval_results, result.unique_labels, 
                           eigenspace_matrix, CLASSIFIER_EIGENSPACE);
       printConfusionMatrix(eigenspace_matrix, result.unique_labels, "EIGENSPACE");
     }
     
     // Display GUI comparison window
     std::cout << "\nDisplaying confusion matrix comparison..." << std::endl;
     displayConfusionMatrixComparison(eval_results, result.unique_labels, 
                                     "Batch Processing - Confusion Matrix Comparison");
   }
   
   std::cout << "\nBatch processing complete!" << std::endl;
   
   return 0;
 }