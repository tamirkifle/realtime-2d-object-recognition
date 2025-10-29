/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of evaluation utilities for confusion
 * matrix generation and performance analysis with side-by-side
 * classifier comparison.
 */

 #include "evaluation.h"
 #include <iostream>
 #include <fstream>
 #include <sstream>
 #include <iomanip>
 #include <ctime>
 #include <algorithm>
 
 std::string classifierTypeToString(ClassifierType classifier) {
   switch (classifier) {
     case CLASSIFIER_BASELINE: return "baseline";
     case CLASSIFIER_EIGENSPACE: return "eigenspace";
     default: return "unknown";
   }
 }
 
 ClassifierType stringToClassifierType(const std::string &str) {
   if (str == "baseline") return CLASSIFIER_BASELINE;
   if (str == "eigenspace") return CLASSIFIER_EIGENSPACE;
   return CLASSIFIER_UNKNOWN;
 }
 
 int recordEvaluation(std::vector<EvaluationResult> &results,
                      const std::string &true_label,
                      const std::string &predicted_label,
                      double distance, double confidence,
                      ClassifierType classifier) {
   EvaluationResult er;
   er.true_label = true_label;
   er.predicted_label = predicted_label;
   er.distance = distance;
   er.confidence = confidence;
   er.classifier = classifier;
   results.push_back(er);
   return 0;
 }
 
 int buildConfusionMatrix(const std::vector<EvaluationResult> &results,
                          const std::vector<std::string> &labels,
                          std::vector<std::vector<int>> &confusion_matrix,
                          ClassifierType classifier) {
   int n = labels.size();
   confusion_matrix.clear();
   confusion_matrix.resize(n, std::vector<int>(n, 0));
   
   std::map<std::string, int> label_to_index;
   for (size_t i = 0; i < labels.size(); i++) {
     label_to_index[labels[i]] = i;
   }
   
   for (const auto &result : results) {
     if (result.classifier != classifier) continue;
     
     auto true_it = label_to_index.find(result.true_label);
     auto pred_it = label_to_index.find(result.predicted_label);
     
     if (true_it != label_to_index.end() && pred_it != label_to_index.end()) {
       int true_idx = true_it->second;
       int pred_idx = pred_it->second;
       confusion_matrix[true_idx][pred_idx]++;
     }
   }
   
   return 0;
 }
 
 int printConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                          const std::vector<std::string> &labels,
                          const std::string &classifier_name) {
   int n = labels.size();
   
   if (!classifier_name.empty()) {
     std::cout << "\n========== CONFUSION MATRIX (" << classifier_name << ") ==========" << std::endl;
   } else {
     std::cout << "\n========== CONFUSION MATRIX ==========" << std::endl;
   }
   std::cout << "Rows = True Label, Columns = Predicted Label\n" << std::endl;
   
   std::cout << std::setw(12) << " ";
   for (const auto &label : labels) {
     std::cout << std::setw(12) << label;
   }
   std::cout << std::endl;
   
   std::cout << std::string(12 + 12 * n, '-') << std::endl;
   
   for (int i = 0; i < n; i++) {
     std::cout << std::setw(12) << labels[i];
     for (int j = 0; j < n; j++) {
       std::cout << std::setw(12) << confusion_matrix[i][j];
     }
     std::cout << std::endl;
   }
   
   std::cout << "\n======================================" << std::endl;
   
   double accuracy = computeAccuracy(confusion_matrix);
   std::cout << "Overall Accuracy: " << std::fixed << std::setprecision(2) 
             << (accuracy * 100.0) << "%" << std::endl;
   std::cout << "======================================\n" << std::endl;
   
   return 0;
 }
 
 cv::Mat renderConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                                const std::vector<std::string> &labels,
                                const std::string &classifier_name) {
   int n = labels.size();
   if (n == 0) {
     return cv::Mat(100, 100, CV_8UC3, cv::Scalar(40, 40, 40));
   }
   
   int cell_size = 80;
   int label_width = 100;
   int header_height = 80;
   int footer_height = 60;
   
   int width = label_width + n * cell_size + 20;
   int height = header_height + n * cell_size + footer_height;
   
   cv::Mat display(height, width, CV_8UC3, cv::Scalar(40, 40, 40));
   
   cv::putText(display, classifier_name, cv::Point(width / 2 - 50, 35),
               cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(100, 200, 255), 2);
   
   cv::putText(display, "True vs Predicted", cv::Point(width / 2 - 60, 60),
               cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
   
   int max_value = 0;
   int total_samples = 0;
   for (int i = 0; i < n; i++) {
     for (int j = 0; j < n; j++) {
       if (confusion_matrix[i][j] > max_value) {
         max_value = confusion_matrix[i][j];
       }
       total_samples += confusion_matrix[i][j];
     }
   }
   
   int grid_start_x = label_width + 10;
   int grid_start_y = header_height;
   
   for (int j = 0; j < n; j++) {
     int x = grid_start_x + j * cell_size + cell_size / 2;
     int y = grid_start_y - 10;
     
     cv::putText(display, labels[j], cv::Point(x - 20, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
   }
   
   for (int i = 0; i < n; i++) {
     int x = label_width - 10;
     int y = grid_start_y + i * cell_size + cell_size / 2 + 5;
     
     cv::putText(display, labels[i], cv::Point(x - 60, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
   }
   
   for (int i = 0; i < n; i++) {
     for (int j = 0; j < n; j++) {
       int value = confusion_matrix[i][j];
       int x = grid_start_x + j * cell_size;
       int y = grid_start_y + i * cell_size;
       
       cv::Scalar cell_color;
       if (i == j) {
         float intensity = (max_value > 0) ? (float)value / max_value : 0;
         int green = 50 + (int)(intensity * 155);
         cell_color = cv::Scalar(40, green, 40);
       } else {
         if (value > 0) {
           float intensity = (max_value > 0) ? (float)value / max_value : 0;
           int red = 80 + (int)(intensity * 175);
           cell_color = cv::Scalar(40, 40, red);
         } else {
           cell_color = cv::Scalar(60, 60, 60);
         }
       }
       
       cv::rectangle(display, cv::Point(x, y), 
                    cv::Point(x + cell_size, y + cell_size),
                    cell_color, -1);
       
       cv::rectangle(display, cv::Point(x, y), 
                    cv::Point(x + cell_size, y + cell_size),
                    cv::Scalar(100, 100, 100), 2);
       
       std::ostringstream oss;
       oss << value;
       std::string value_text = oss.str();
       
       cv::Scalar text_color = (value > 0) ? 
         cv::Scalar(255, 255, 255) : cv::Scalar(120, 120, 120);
       
       int text_x = x + cell_size / 2 - 8;
       int text_y = y + cell_size / 2 + 8;
       
       cv::putText(display, value_text, cv::Point(text_x, text_y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2);
       
       if (total_samples > 0 && value > 0) {
         float percentage = (float)value / total_samples * 100.0f;
         std::ostringstream pct_oss;
         pct_oss << std::fixed << std::setprecision(0) << percentage << "%";
         std::string pct_text = pct_oss.str();
         
         int pct_x = x + cell_size / 2 - 15;
         int pct_y = y + cell_size - 12;
         
         cv::putText(display, pct_text, cv::Point(pct_x, pct_y),
                     cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(180, 180, 180), 1);
       }
     }
   }
   
   double accuracy = computeAccuracy(confusion_matrix);
   
   int footer_y = grid_start_y + n * cell_size + 30;
   
   std::ostringstream stats_ss;
   stats_ss << "Samples: " << total_samples 
            << "  |  Acc: " << std::fixed << std::setprecision(1) 
            << (accuracy * 100.0) << "%";
   
   cv::putText(display, stats_ss.str(), cv::Point(width / 2 - 80, footer_y),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(100, 200, 255), 1);
   
   return display;
 }
 
 int displayConfusionMatrixComparison(const std::vector<EvaluationResult> &results,
                                      const std::vector<std::string> &labels,
                                      const std::string &window_title) {
   std::map<ClassifierType, int> classifier_counts;
   for (const auto &result : results) {
     classifier_counts[result.classifier]++;
   }
   
   std::vector<ClassifierType> active_classifiers;
   if (classifier_counts[CLASSIFIER_BASELINE] > 0) {
     active_classifiers.push_back(CLASSIFIER_BASELINE);
   }
   if (classifier_counts[CLASSIFIER_EIGENSPACE] > 0) {
     active_classifiers.push_back(CLASSIFIER_EIGENSPACE);
   }
   
   if (active_classifiers.empty()) {
     std::cout << "No evaluation results found!" << std::endl;

     return -1;
   }
   
   std::vector<cv::Mat> matrix_images;
   std::map<ClassifierType, std::vector<std::vector<int>>> matrices;
   
   for (auto classifier : active_classifiers) {
     std::vector<std::vector<int>> confusion_matrix;
     buildConfusionMatrix(results, labels, confusion_matrix, classifier);
     matrices[classifier] = confusion_matrix;
     
     std::string classifier_name = classifierTypeToString(classifier);
     std::transform(classifier_name.begin(), classifier_name.end(), 
                    classifier_name.begin(), ::toupper);
     
     cv::Mat matrix_img = renderConfusionMatrix(confusion_matrix, labels, classifier_name);
     matrix_images.push_back(matrix_img);
   }
   
   int spacing = 20;
   int total_width = 0;
   int max_height = 0;
   
   for (const auto &img : matrix_images) {
     total_width += img.cols;
     if (img.rows > max_height) {
       max_height = img.rows;
     }
   }
   total_width += spacing * (matrix_images.size() - 1) + 40;
   
   int header_height = 80;
   int footer_height = 80;
   int display_height = header_height + max_height + footer_height;
   
   cv::Mat display(display_height, total_width, CV_8UC3, cv::Scalar(30, 30, 30));
   
   std::string title = (active_classifiers.size() > 1) ? 
                       "CONFUSION MATRIX COMPARISON" : "CONFUSION MATRIX";
   cv::putText(display, title, 
               cv::Point(total_width / 2 - 200, 40),
               cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2);
   
   std::string subtitle = (active_classifiers.size() > 1) ? 
                          "Side-by-Side Classifier Performance" : 
                          "Classifier Performance";
   cv::putText(display, subtitle, 
               cv::Point(total_width / 2 - 150, 65),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
   
   int x_offset = 20;
   for (size_t i = 0; i < matrix_images.size(); i++) {
     cv::Mat &img = matrix_images[i];
     int y_offset = header_height + (max_height - img.rows) / 2;
     
     cv::Rect roi(x_offset, y_offset, img.cols, img.rows);
     img.copyTo(display(roi));
     
     x_offset += img.cols + spacing;
   }
   
   int footer_y = header_height + max_height + 40;
   cv::putText(display, "Press 'S' to save screenshots  |  ESC to close", 
               cv::Point(total_width / 2 - 200, footer_y),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
   
   cv::namedWindow(window_title, cv::WINDOW_AUTOSIZE);
   cv::imshow(window_title, display);
   
   bool running = true;
   while (running) {
     int key = cv::waitKey(100);
     
     if (key == 27) {
       running = false;
     } else if (key == 's' || key == 'S') {
       auto now = std::time(nullptr);
       auto tm = *std::localtime(&now);
       std::ostringstream timestamp_ss;
       timestamp_ss << std::put_time(&tm, "%Y%m%d_%H%M%S");
       std::string timestamp = timestamp_ss.str();
       
       int files_saved = 0;
       
       for (size_t i = 0; i < active_classifiers.size(); i++) {
         std::string classifier_name = classifierTypeToString(active_classifiers[i]);
         std::string filename = "confusion_matrix_" + classifier_name + "_" + timestamp + ".jpg";
         
         std::string display_name = classifier_name;
         std::transform(display_name.begin(), display_name.end(), 
                       display_name.begin(), ::toupper);
         
         cv::Mat individual = renderConfusionMatrix(matrices[active_classifiers[i]], 
                                                     labels, 
                                                     display_name);
         cv::imwrite(filename, individual);
         std::cout << "Saved " << classifier_name << " confusion matrix: " << filename << std::endl;
         files_saved++;
       }
       
       std::string comparison_filename = "confusion_matrix_comparison_" + timestamp + ".jpg";
       cv::imwrite(comparison_filename, display);
       std::cout << "Saved comparison view: " << comparison_filename << std::endl;
       files_saved++;
       
       cv::Mat saved_msg = display.clone();
       cv::rectangle(saved_msg, cv::Point(total_width / 2 - 150, display_height / 2 - 60),
                    cv::Point(total_width / 2 + 150, display_height / 2 + 60),
                    cv::Scalar(60, 100, 60), -1);
       cv::rectangle(saved_msg, cv::Point(total_width / 2 - 150, display_height / 2 - 60),
                    cv::Point(total_width / 2 + 150, display_height / 2 + 60),
                    cv::Scalar(100, 200, 100), 3);
       
       cv::putText(saved_msg, "SAVED!", cv::Point(total_width / 2 - 50, display_height / 2 - 20),
                   cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2);
       
       std::ostringstream msg_ss;
       msg_ss << files_saved << " file" << (files_saved > 1 ? "s" : "") << " saved";
       cv::putText(saved_msg, msg_ss.str().c_str(), 
                   cv::Point(total_width / 2 - 70, display_height / 2 + 15),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
       
       cv::putText(saved_msg, comparison_filename.c_str(), 
                   cv::Point(total_width / 2 - 140, display_height / 2 + 45),
                   cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(180, 180, 180), 1);
       
       cv::imshow(window_title, saved_msg);
       cv::waitKey(1500);
       cv::imshow(window_title, display);
     }
   }
   
   cv::destroyWindow(window_title);
   return 0;
 }
 
 double computeAccuracy(const std::vector<std::vector<int>> &confusion_matrix) {
   int correct = 0;
   int total = 0;
   
   for (size_t i = 0; i < confusion_matrix.size(); i++) {
     for (size_t j = 0; j < confusion_matrix[i].size(); j++) {
       total += confusion_matrix[i][j];
       if (i == j) {
         correct += confusion_matrix[i][j];
       }
     }
   }
   
   if (total == 0) return 0.0;
   return static_cast<double>(correct) / total;
 }
 
 int saveEvaluationResults(const std::vector<EvaluationResult> &results,
                           const std::string &filename) {
   std::ofstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open file: " << filename << std::endl;
     return -1;
   }
   
   file << "true_label,predicted_label,distance,confidence,classifier" << std::endl;
   
   for (const auto &result : results) {
     file << result.true_label << ","
          << result.predicted_label << ","
          << std::fixed << std::setprecision(6)
          << result.distance << ","
          << result.confidence << ","
          << classifierTypeToString(result.classifier) << std::endl;
   }
   
   file.close();
   std::cout << "Saved " << results.size() << " evaluation results to " 
             << filename << std::endl;
   return 0;
 }
 
 int loadEvaluationResults(const std::string &filename,
                           std::vector<EvaluationResult> &results) {
   results.clear();
   
   std::ifstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open file: " << filename << std::endl;
     return -1;
   }
   
   std::string line;
   bool first_line = true;
   
   while (std::getline(file, line)) {
     if (first_line) {
       first_line = false;
       continue;
     }
     
     if (line.empty()) continue;
     
     std::stringstream ss(line);
     std::string token;
     EvaluationResult er;
     
     std::getline(ss, er.true_label, ',');
     std::getline(ss, er.predicted_label, ',');
     
     std::getline(ss, token, ',');
     er.distance = std::stod(token);
     
     std::getline(ss, token, ',');
     er.confidence = std::stod(token);
     
     std::getline(ss, token, ',');
     if (!token.empty()) {
       er.classifier = stringToClassifierType(token);
     } else {
       er.classifier = CLASSIFIER_BASELINE;
     }
     
     results.push_back(er);
   }
   
   file.close();
   return results.size();
 }
 
 std::string promptForTrueLabelGUI() {
   std::string label = "";
   cv::Mat dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
   
   cv::namedWindow("Enter True Label", cv::WINDOW_AUTOSIZE);
   
   while (true) {
     dialog.setTo(cv::Scalar(50, 50, 50));
     
     cv::putText(dialog, "EVALUATION MODE", cv::Point(140, 35),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 200, 100), 2);
     
     cv::putText(dialog, "Enter TRUE label for this object:", cv::Point(20, 75),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
     
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(480, 125),
                   cv::Scalar(70, 70, 70), -1);
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(480, 125),
                   cv::Scalar(150, 150, 150), 2);
     
     cv::putText(dialog, label, cv::Point(30, 112),
                 cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
     
     cv::putText(dialog, "Press ENTER to confirm, ESC to cancel", cv::Point(80, 160),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
     
     cv::putText(dialog, "Type: Backspace to delete", cv::Point(120, 180),
                 cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(150, 150, 150), 1);
     
     cv::imshow("Enter True Label", dialog);
     
     char key = cv::waitKey(0);
     
     if (key == 27) {
       cv::destroyWindow("Enter True Label");
       return "";
     } else if (key == 13 || key == 10) {
       cv::destroyWindow("Enter True Label");
       return label;
     } else if (key == 8 || key == 127) {
       if (!label.empty()) {
         label.pop_back();
       }
     } else if (key >= 32 && key <= 126) {
       if (label.length() < 20) {
         label += key;
       }
     }
   }
 }
 
 std::string promptForTrueLabel() {
   std::string label;
   std::cout << "\n=== EVALUATION MODE ===" << std::endl;
   std::cout << "Enter TRUE label for this object: ";
   std::getline(std::cin, label);
   return label;
 }