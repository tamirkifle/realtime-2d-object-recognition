/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of 2D eigenspace embedding visualization.
 * Uses PCA to project high-dimensional embeddings to 2D for visual
 * analysis of cluster separation and training data distribution.
 */

 #include "embedding_viz.h"
 #include <iostream>
 #include <set>
 #include <map>
 #include <sstream>
 #include <iomanip>
 #include <ctime>
 
 int visualizeEmbeddings2D(const std::vector<EmbeddingFeature> &embeddings,
                           const std::string &window_name) {
   if (embeddings.size() < 2) {
     std::cerr << "Need at least 2 embeddings for visualization" << std::endl;
     return -1;
   }
   
   // Extract unique labels and assign distinct colors
   std::set<std::string> unique_labels_set;
   for (const auto &emb : embeddings) {
     unique_labels_set.insert(emb.label);
   }
   
   std::map<std::string, cv::Scalar> label_colors;
   std::vector<cv::Scalar> colors = {
     cv::Scalar(255, 0, 0),     // Blue
     cv::Scalar(0, 255, 0),     // Green
     cv::Scalar(0, 0, 255),     // Red
     cv::Scalar(255, 255, 0),   // Cyan
     cv::Scalar(255, 0, 255),   // Magenta
     cv::Scalar(0, 255, 255),   // Yellow
     cv::Scalar(128, 0, 255),   // Purple
     cv::Scalar(255, 128, 0)    // Orange
   };
   
   int color_idx = 0;
   for (const auto &label : unique_labels_set) {
     label_colors[label] = colors[color_idx % colors.size()];
     color_idx++;
   }
   
   // Convert embeddings to matrix for PCA
   int n_samples = embeddings.size();
   int n_dims = embeddings[0].embedding.cols;
   
   cv::Mat data(n_samples, n_dims, CV_32F);
   std::vector<std::string> point_labels(n_samples);
   
   for (int i = 0; i < n_samples; i++) {
     for (int j = 0; j < n_dims; j++) {
       data.at<float>(i, j) = embeddings[i].embedding.at<float>(0, j);
     }
     point_labels[i] = embeddings[i].label;
   }
   
   // Apply PCA to reduce to 2D
   cv::PCA pca(data, cv::Mat(), cv::PCA::DATA_AS_ROW, 2);
   cv::Mat projected = pca.project(data);
   
   // Find bounds for scaling to plot area
   double min_x = projected.at<float>(0, 0);
   double max_x = min_x;
   double min_y = projected.at<float>(0, 1);
   double max_y = min_y;
   
   for (int i = 0; i < n_samples; i++) {
     float x = projected.at<float>(i, 0);
     float y = projected.at<float>(i, 1);
     if (x < min_x) min_x = x;
     if (x > max_x) max_x = x;
     if (y < min_y) min_y = y;
     if (y > max_y) max_y = y;
   }
   
   // Add margin around data
   double range_x = max_x - min_x;
   double range_y = max_y - min_y;
   if (range_x < 1e-6) range_x = 1.0;
   if (range_y < 1e-6) range_y = 1.0;
   
   min_x -= range_x * 0.1;
   max_x += range_x * 0.1;
   min_y -= range_y * 0.1;
   max_y += range_y * 0.1;
   
   // Create plot canvas
   int plot_width = 800;
   int plot_height = 600;
   int margin = 60;
   
   cv::Mat plot(plot_height, plot_width, CV_8UC3, cv::Scalar(245, 245, 245));
   
   // Draw axes
   cv::line(plot, cv::Point(margin, plot_height - margin), 
            cv::Point(plot_width - margin, plot_height - margin),
            cv::Scalar(100, 100, 100), 2);
   cv::line(plot, cv::Point(margin, margin), 
            cv::Point(margin, plot_height - margin),
            cv::Scalar(100, 100, 100), 2);
   
   // Draw title
   cv::putText(plot, "Eigenspace Embeddings - 2D Projection", 
               cv::Point(plot_width / 2 - 200, 30),
               cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 0), 2);
   
   // Draw axis labels
   cv::putText(plot, "First Principal Component", 
               cv::Point(plot_width / 2 - 100, plot_height - 10),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(80, 80, 80), 1);
   cv::putText(plot, "Second PC", 
               cv::Point(10, plot_height / 2),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(80, 80, 80), 1);
   
   // Plot each embedding as colored point
   int plot_area_width = plot_width - 2 * margin;
   int plot_area_height = plot_height - 2 * margin;
   
   for (int i = 0; i < n_samples; i++) {
     float x = projected.at<float>(i, 0);
     float y = projected.at<float>(i, 1);
     
     // Scale to plot coordinates
     int px = margin + (x - min_x) / (max_x - min_x) * plot_area_width;
     int py = margin + (1.0 - (y - min_y) / (max_y - min_y)) * plot_area_height;
     
     // Draw point with label-specific color
     cv::Scalar color = label_colors[point_labels[i]];
     cv::circle(plot, cv::Point(px, py), 8, color, -1);
     cv::circle(plot, cv::Point(px, py), 8, cv::Scalar(0, 0, 0), 2);
   }
   
   // Draw legend
   int legend_x = plot_width - 150;
   int legend_y = 80;
   
   cv::rectangle(plot, cv::Point(legend_x - 10, legend_y - 20),
                 cv::Point(plot_width - 20, legend_y + label_colors.size() * 25),
                 cv::Scalar(255, 255, 255), -1);
   cv::rectangle(plot, cv::Point(legend_x - 10, legend_y - 20),
                 cv::Point(plot_width - 20, legend_y + label_colors.size() * 25),
                 cv::Scalar(180, 180, 180), 1);
   
   for (const auto &pair : label_colors) {
     cv::circle(plot, cv::Point(legend_x, legend_y), 6, pair.second, -1);
     cv::circle(plot, cv::Point(legend_x, legend_y), 6, cv::Scalar(0, 0, 0), 1);
     cv::putText(plot, pair.first, cv::Point(legend_x + 15, legend_y + 5),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1);
     legend_y += 25;
   }
   
   // Display plot and wait for key
   cv::namedWindow(window_name, cv::WINDOW_AUTOSIZE);
   cv::imshow(window_name, plot);
   
   char key = cv::waitKey(0);
   if (key == 's' || key == 'S') {
     // Save screenshot with timestamp
     std::time_t t = std::time(nullptr);
     auto tm = *std::localtime(&t);
     std::ostringstream filename;
     filename << "embedding_2d_" << std::put_time(&tm, "%Y%m%d_%H%M%S") << ".jpg";
     cv::imwrite(filename.str(), plot);
     std::cout << "Saved: " << filename.str() << std::endl;
   }
   
   cv::destroyWindow(window_name);
   return 0;
 }