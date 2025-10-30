/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of confusion matrix GUI components.
 * Provides interactive dialogs for evaluation label input and visual
 * rendering of confusion matrices with color coding and metrics.
 */

 #include "confusion_matrix_gui.h"
 #include <iostream>
 #include <sstream>
 #include <iomanip>
 #include <ctime>
 #include <algorithm>
 
 std::string promptForTrueLabelGUI() {
   std::string label = "";
   cv::Mat dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
   
   cv::namedWindow("Enter True Label", cv::WINDOW_AUTOSIZE);
   
   while (true) {
     dialog.setTo(cv::Scalar(50, 50, 50));
     
     // Draw dialog header
     cv::putText(dialog, "EVALUATION MODE", cv::Point(140, 35),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 200, 100), 2);
     
     cv::putText(dialog, "Enter TRUE label for this object:", cv::Point(20, 75),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
     
     // Draw text input box
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(480, 125),
                   cv::Scalar(70, 70, 70), -1);
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(480, 125),
                   cv::Scalar(150, 150, 150), 2);
     
     cv::putText(dialog, label, cv::Point(30, 112),
                 cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
     
     // Draw instructions
     cv::putText(dialog, "Press ENTER to confirm, ESC to cancel", cv::Point(80, 160),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
     
     cv::putText(dialog, "Type: Backspace to delete", cv::Point(120, 180),
                 cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(150, 150, 150), 1);
     
     cv::imshow("Enter True Label", dialog);
     
     // Handle keyboard input
     char key = cv::waitKey(0);
     
     if (key == 27) {  // ESC
       cv::destroyWindow("Enter True Label");
       return "";
     } else if (key == 13 || key == 10) {  // ENTER
       cv::destroyWindow("Enter True Label");
       return label;
     } else if (key == 8 || key == 127) {  // BACKSPACE
       if (!label.empty()) {
         label.pop_back();
       }
     } else if (key >= 32 && key <= 126) {  // Printable characters
       if (label.length() < 20) {
         label += key;
       }
     }
   }
 }
 
 cv::Mat renderConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                                const std::vector<std::string> &labels,
                                const std::string &classifier_name) {
   int n = labels.size();
   if (n == 0) {
     return cv::Mat(100, 100, CV_8UC3, cv::Scalar(40, 40, 40));
   }
   
   // Define layout dimensions
   int cell_size = 80;
   int label_width = 100;
   int header_height = 80;
   int footer_height = 60;
   
   int width = label_width + n * cell_size + 20;
   int height = header_height + n * cell_size + footer_height;
   
   cv::Mat display(height, width, CV_8UC3, cv::Scalar(40, 40, 40));
   
   // Draw title
   cv::putText(display, classifier_name, cv::Point(width / 2 - 50, 35),
               cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(100, 200, 255), 2);
   
   cv::putText(display, "True vs Predicted", cv::Point(width / 2 - 60, 60),
               cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
   
   // Find maximum value for color scaling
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
   
   // Draw column labels (predicted)
   for (int j = 0; j < n; j++) {
     int x = grid_start_x + j * cell_size + cell_size / 2;
     int y = grid_start_y - 10;
     
     cv::putText(display, labels[j], cv::Point(x - 20, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
   }
   
   // Draw row labels (true)
   for (int i = 0; i < n; i++) {
     int x = label_width - 10;
     int y = grid_start_y + i * cell_size + cell_size / 2 + 5;
     
     cv::putText(display, labels[i], cv::Point(x - 60, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
   }
   
   // Draw confusion matrix cells
   for (int i = 0; i < n; i++) {
     for (int j = 0; j < n; j++) {
       int value = confusion_matrix[i][j];
       int x = grid_start_x + j * cell_size;
       int y = grid_start_y + i * cell_size;
       
       // Determine cell color based on position and value
       cv::Scalar cell_color;
       if (i == j) {
         // Diagonal: correct predictions (green)
         float intensity = (max_value > 0) ? (float)value / max_value : 0;
         int green = 50 + (int)(intensity * 155);
         cell_color = cv::Scalar(40, green, 40);
       } else {
         // Off-diagonal: errors (red if any, gray if zero)
         if (value > 0) {
           float intensity = (max_value > 0) ? (float)value / max_value : 0;
           int red = 80 + (int)(intensity * 175);
           cell_color = cv::Scalar(40, 40, red);
         } else {
           cell_color = cv::Scalar(60, 60, 60);
         }
       }
       
       // Fill cell
       cv::rectangle(display, cv::Point(x, y), 
                    cv::Point(x + cell_size, y + cell_size),
                    cell_color, -1);
       
       // Draw cell border
       cv::rectangle(display, cv::Point(x, y), 
                    cv::Point(x + cell_size, y + cell_size),
                    cv::Scalar(100, 100, 100), 2);
       
       // Draw count value
       std::ostringstream oss;
       oss << value;
       std::string value_text = oss.str();
       
       cv::Scalar text_color = (value > 0) ? 
         cv::Scalar(255, 255, 255) : cv::Scalar(120, 120, 120);
       
       int text_x = x + cell_size / 2 - 8;
       int text_y = y + cell_size / 2 + 8;
       
       cv::putText(display, value_text, cv::Point(text_x, text_y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2);
       
       // Draw percentage if non-zero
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
   
   // Calculate and display accuracy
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
   // Count results by classifier type
   std::map<ClassifierType, int> classifier_counts;
   for (const auto &result : results) {
     classifier_counts[result.classifier]++;
   }
   
   // Determine which classifiers have results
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
   
   // Render each active classifier's confusion matrix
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
   
   // Calculate layout dimensions for side-by-side display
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
   
   // Draw comparison title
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
   
   // Place matrices side by side
   int x_offset = 20;
   for (size_t i = 0; i < matrix_images.size(); i++) {
     cv::Mat &img = matrix_images[i];
     int y_offset = header_height + (max_height - img.rows) / 2;
     
     cv::Rect roi(x_offset, y_offset, img.cols, img.rows);
     img.copyTo(display(roi));
     
     x_offset += img.cols + spacing;
   }
   
   // Draw footer instructions
   int footer_y = header_height + max_height + 40;
   cv::putText(display, "Press 'S' to save screenshots  |  ESC to close", 
               cv::Point(total_width / 2 - 200, footer_y),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
   
   cv::namedWindow(window_title, cv::WINDOW_AUTOSIZE);
   cv::imshow(window_title, display);
   
   // Handle keyboard input
   bool running = true;
   while (running) {
     int key = cv::waitKey(100);
     
     if (key == 27) {  // ESC
       running = false;
     } else if (key == 's' || key == 'S') {  // Save screenshots
       auto now = std::time(nullptr);
       auto tm = *std::localtime(&now);
       std::ostringstream timestamp_ss;
       timestamp_ss << std::put_time(&tm, "%Y%m%d_%H%M%S");
       std::string timestamp = timestamp_ss.str();
       
       int files_saved = 0;
       
       // Save individual confusion matrices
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
       
       // Save comparison view
       std::string comparison_filename = "confusion_matrix_comparison_" + timestamp + ".jpg";
       cv::imwrite(comparison_filename, display);
       std::cout << "Saved comparison view: " << comparison_filename << std::endl;
       files_saved++;
       
       // Show confirmation overlay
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