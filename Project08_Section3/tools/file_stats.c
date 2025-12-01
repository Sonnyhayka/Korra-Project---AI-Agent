/*
 * File: file_stats.c
 * Author: Sonny Haykasaryan
 * Course: COMPE 475 – Microprocessors
 * Institution: San Diego State University
 * Module: 08 – Korra - Full Stack Containerization
 * Section: 3
 * Date Created: November 30, 2025
 * Version: 4.0
 * License: Educational Use
 *
 * Compilation:
 *     Windows: gcc -o file_stats.exe file_stats.c
 *     Linux/Mac: gcc -o file_stats file_stats.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

typedef struct {
    long lines;
    long words;
    long characters;
    long size_bytes;
    char filename[256];
} FileStats;

void output_langgraph_json(const FileStats *stats) {
    printf("{\n");
    printf("  \"tool\": \"file_stats\",\n");
    printf("  \"filename\": \"%s\",\n", stats->filename);
    printf("  \"lines\": %ld,\n", stats->lines);
    printf("  \"words\": %ld,\n", stats->words);
    printf("  \"characters\": %ld,\n", stats->characters);
    printf("  \"size_bytes\": %ld,\n", stats->size_bytes);
    printf("  \"status\": \"success\"\n");
    printf("}\n");
}

void output_error_json(const char *error_msg) {
    printf("{\n");
    printf("  \"tool\": \"file_stats\",\n");
    printf("  \"error\": \"%s\",\n", error_msg);
    printf("  \"status\": \"error\"\n");
    printf("}\n");
}

int analyze_file(const char *filename, FileStats *stats) {
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        return -1;
    }
    
    fseek(file, 0, SEEK_END);
    stats->size_bytes = ftell(file);
    rewind(file);
    
    stats->lines = 0;
    stats->words = 0; 
    stats->characters = 0;
    strncpy(stats->filename, filename, sizeof(stats->filename) - 1);
    stats->filename[sizeof(stats->filename) - 1] = '\0';
    
    int ch;
    int in_word = 0;
    
    while ((ch = fgetc(file)) != EOF) {
        stats->characters++;
        
        if (ch == '\n') {
            stats->lines++;
        }
        
        if (isspace(ch)) {
            in_word = 0;
        } else if (!in_word) {
            in_word = 1;
            stats->words++;
        }
    }
    
    fclose(file);
    return 0;
}

int main(int argc, char *argv[]) {
    if (argc != 2) {
        output_error_json("Usage: file_stats <filename>");
        return 1;
    }
    
    FileStats stats;
    if (analyze_file(argv[1], &stats) == 0) {
        output_langgraph_json(&stats);
        return 0;
    } else {
        output_error_json("Failed to analyze file");
        return 1;
    }
}
