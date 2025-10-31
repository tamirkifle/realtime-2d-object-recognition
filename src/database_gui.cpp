/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of database GUI components.
 * Provides interactive dialogs for label input and full database
 * management interface with view, delete, rename, and clear operations.
 */

 #include "database_gui.h"
 #include "database.h"
 #include <opencv2/opencv.hpp>
 #include <iostream>
 #include <sstream>
 #include <map>
 
std::string promptForLabelGUI(const std::string &mode) {
  std::string label = "";
  cv::Mat dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
  
  cv::namedWindow("Enter Object Label", cv::WINDOW_AUTOSIZE);
  
  // Choose colors and text based on training mode
  cv::Scalar header_color;
  std::string header_text;
  std::string subtitle_text;
  
  if (mode == "eigenspace") {
    header_color = cv::Scalar(100, 200, 255);  // Orange/gold for eigenspace
    header_text = "EIGENSPACE TRAINING";
    subtitle_text = "Save to eigenspace embedding database";
  } else {
    header_color = cv::Scalar(255, 200, 100);  // Blue for baseline
    header_text = "BASELINE TRAINING";
    subtitle_text = "Save features + prepare embedding image";
  }
  
  while (true) {
    dialog.setTo(cv::Scalar(50, 50, 50));
    
    // Draw dialog header
    cv::putText(dialog, header_text, cv::Point(120, 35),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, header_color, 2);
    
    // Draw subtitle
    cv::putText(dialog, subtitle_text, cv::Point(80, 55),
                cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(180, 180, 180), 1);

     
    cv::putText(dialog, "Enter object label/name:", cv::Point(20, 80),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    
    // Draw text input box
    cv::rectangle(dialog, cv::Point(20, 95), cv::Point(480, 130),
                  cv::Scalar(70, 70, 70), -1);
    cv::rectangle(dialog, cv::Point(20, 95), cv::Point(480, 130),
                  cv::Scalar(150, 150, 150), 2);
    
    cv::putText(dialog, label, cv::Point(30, 117),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
    
    // Draw instructions
    cv::putText(dialog, "Press ENTER to confirm, ESC to cancel", cv::Point(80, 165),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
    
    cv::putText(dialog, "Type: Backspace to delete", cv::Point(120, 185),
                cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(150, 150, 150), 1);

     
     cv::imshow("Enter Object Label", dialog);
     
     // Handle keyboard input
     char key = cv::waitKey(0);
     
     if (key == 27) {  // ESC
       cv::destroyWindow("Enter Object Label");
       return "";
     } else if (key == 13 || key == 10) {  // ENTER
       cv::destroyWindow("Enter Object Label");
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
 
 int openDatabaseManagementGUI(const std::string &filename) {
   // Load database and compute label statistics
   std::vector<LabeledFeature> database;
   readDatabase(filename, database);
   
   std::map<std::string, int> label_counts;
   getLabelCounts(database, label_counts);
   
   int window_width = 600;
   int window_height = 500;
   int selected_index = 0;
   std::vector<std::string> labels;
   
   // Extract unique labels
   for (const auto &pair : label_counts) {
     labels.push_back(pair.first);
   }
   
   // Handle empty database case
   if (labels.empty()) {
     cv::Mat empty_dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
     cv::putText(empty_dialog, "DATABASE EMPTY", cv::Point(150, 80),
                 cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
     cv::putText(empty_dialog, "No training samples found", cv::Point(120, 120),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
     cv::putText(empty_dialog, "Press any key to close", cv::Point(150, 160),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
     
     cv::namedWindow("Database Management", cv::WINDOW_AUTOSIZE);
     cv::imshow("Database Management", empty_dialog);
     cv::waitKey(0);
     cv::destroyWindow("Database Management");
     return 0;
   }
   
   cv::namedWindow("Database Management", cv::WINDOW_AUTOSIZE);
   
   // Main GUI loop
   bool running = true;
   while (running) {
     cv::Mat dialog(window_height, window_width, CV_8UC3, cv::Scalar(40, 40, 40));
     
     // Draw header
     cv::rectangle(dialog, cv::Point(10, 10), cv::Point(window_width - 10, 50),
                   cv::Scalar(60, 60, 80), -1);
     cv::putText(dialog, "DATABASE MANAGEMENT", cv::Point(180, 37),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
     
     // Draw sample count
     std::ostringstream total_ss;
     total_ss << "Total samples: " << database.size();
     cv::putText(dialog, total_ss.str(), cv::Point(20, 75),
                 cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
     
     // Draw label list container
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(window_width - 20, 350),
                   cv::Scalar(50, 50, 50), -1);
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(window_width - 20, 350),
                   cv::Scalar(100, 100, 100), 2);
     
     // Draw labels with selection highlighting
     int y = 110;
     for (size_t i = 0; i < labels.size(); i++) {
       cv::Scalar bg_color = (i == selected_index) ? 
                             cv::Scalar(80, 120, 160) : cv::Scalar(50, 50, 50);
       cv::Scalar text_color = (i == selected_index) ? 
                               cv::Scalar(255, 255, 255) : cv::Scalar(200, 200, 200);
       
       cv::rectangle(dialog, cv::Point(30, y - 15), cv::Point(window_width - 30, y + 10),
                     bg_color, -1);
       
       std::ostringstream oss;
       oss << labels[i] << " (" << label_counts[labels[i]] << " samples)";
       cv::putText(dialog, oss.str(), cv::Point(40, y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1);
       
       y += 35;
       if (y > 340) break;
     }
     
     // Draw controls section
     cv::putText(dialog, "Controls:", cv::Point(20, 380),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(100, 200, 255), 1);
     
     cv::putText(dialog, "UP/DOWN - Navigate", cv::Point(40, 405),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "D - Delete selected label", cv::Point(40, 425),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "R - Rename selected label", cv::Point(40, 445),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "C - Clear entire database", cv::Point(40, 465),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "ESC - Close", cv::Point(40, 485),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     
     cv::imshow("Database Management", dialog);
     
     // Handle keyboard input
     int key = cv::waitKey(0);
     
     if (key == 27) {  // ESC
       running = false;
     } else if (key == 82 || key == 0) {  // UP arrow
       selected_index = (selected_index > 0) ? selected_index - 1 : labels.size() - 1;
     } else if (key == 84 || key == 1) {  // DOWN arrow
       selected_index = (selected_index + 1) % labels.size();
     } else if (key == 'd' || key == 'D') {  // Delete label
       std::string selected_label = labels[selected_index];
       
       // Confirmation dialog
       cv::Mat confirm(150, 450, CV_8UC3, cv::Scalar(50, 50, 50));
       cv::putText(confirm, "CONFIRM DELETE", cv::Point(130, 35),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 100, 100), 2);
       std::ostringstream confirm_text;
       confirm_text << "Delete all '" << selected_label << "' samples?";
       cv::putText(confirm, confirm_text.str(), cv::Point(30, 70),
                   cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
       cv::putText(confirm, "Y - Yes, delete    N - Cancel", cv::Point(80, 110),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
       
       cv::imshow("Database Management", confirm);
       int confirm_key = cv::waitKey(0);
       
       if (confirm_key == 'y' || confirm_key == 'Y') {
         // Delete label and reload database
         deleteLabelFromDatabase(filename, selected_label);
         
         readDatabase(filename, database);
         label_counts.clear();
         getLabelCounts(database, label_counts);
         labels.clear();
         for (const auto &pair : label_counts) {
           labels.push_back(pair.first);
         }
         
         if (labels.empty()) {
           running = false;
         } else {
           selected_index = std::min(selected_index, (int)labels.size() - 1);
         }
       }
     } else if (key == 'r' || key == 'R') {  // Rename label
       std::string old_label = labels[selected_index];
       std::string new_label = "";
       
       // Rename input dialog
       bool renaming = true;
       while (renaming) {
         cv::Mat rename_dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
         
         cv::putText(rename_dialog, "RENAME LABEL", cv::Point(160, 35),
                     cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 200, 255), 2);
         
         std::ostringstream old_text;
         old_text << "Current: " << old_label;
         cv::putText(rename_dialog, old_text.str(), cv::Point(20, 65),
                     cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
         
         cv::putText(rename_dialog, "New label:", cv::Point(20, 95),
                     cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
         
         cv::rectangle(rename_dialog, cv::Point(20, 105), cv::Point(480, 140),
                       cv::Scalar(70, 70, 70), -1);
         cv::rectangle(rename_dialog, cv::Point(20, 105), cv::Point(480, 140),
                       cv::Scalar(150, 150, 150), 2);
         
         cv::putText(rename_dialog, new_label, cv::Point(30, 127),
                     cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
         
         cv::putText(rename_dialog, "ENTER - Confirm    ESC - Cancel", cv::Point(100, 170),
                     cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
         
         cv::imshow("Database Management", rename_dialog);
         
         int rename_key = cv::waitKey(0);
         
         if (rename_key == 27) {  // ESC
           renaming = false;
         } else if (rename_key == 13 || rename_key == 10) {  // ENTER
           if (!new_label.empty()) {
             // Rename and reload database
             renameLabelInDatabase(filename, old_label, new_label);
             
             readDatabase(filename, database);
             label_counts.clear();
             getLabelCounts(database, label_counts);
             labels.clear();
             for (const auto &pair : label_counts) {
               labels.push_back(pair.first);
             }
           }
           renaming = false;
         } else if (rename_key == 8 || rename_key == 127) {  // BACKSPACE
           if (!new_label.empty()) {
             new_label.pop_back();
           }
         } else if (rename_key >= 32 && rename_key <= 126) {  // Printable characters
           if (new_label.length() < 20) {
             new_label += (char)rename_key;
           }
         }
       }
     } else if (key == 'c' || key == 'C') {  // Clear database
       // Confirmation dialog
       cv::Mat confirm(150, 450, CV_8UC3, cv::Scalar(50, 50, 50));
       cv::putText(confirm, "CLEAR DATABASE", cv::Point(120, 35),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 100, 100), 2);
       cv::putText(confirm, "Delete ALL training samples?", cv::Point(80, 70),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
       cv::putText(confirm, "This cannot be undone!", cv::Point(110, 95),
                   cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 100, 100), 1);
       cv::putText(confirm, "Y - Yes, clear    N - Cancel", cv::Point(90, 125),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
       
       cv::imshow("Database Management", confirm);
       int confirm_key = cv::waitKey(0);
       
       if (confirm_key == 'y' || confirm_key == 'Y') {
         clearDatabase(filename);
         running = false;
       }
     }
   }
   
   cv::destroyWindow("Database Management");
   return 0;
 }