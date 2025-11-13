package com.fag.hadoop;

import com.opencsv.CSVParser;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.Counter;

import java.io.IOException;
import java.util.*;
import java.util.stream.Collectors;

public class NetflixAnalysis {

    public enum DescriptionCounters {
        TOTAL_DESCRIPTIONS,
        TOTAL_WORDS
    }

    // =========================================================================
    // CLASSE MAPPER
    // =========================================================================
    public static class NetflixMapper extends Mapper<LongWritable, Text, Text, Text> {

        private final Text wordKey = new Text();
        private final Text outValue = new Text();
        private static final Text STATS_KEY = new Text("STATS");

        // parser do OpenCSV - corrige quebras incorretas que estavam ocorrendo
        private final CSVParser csvParser = new CSVParser();

        // setar stopwords
        private static final Set<String> stopwords = new HashSet<>(Arrays.asList(
                "a", "an", "and", "the", "in", "on", "of", "to", "for", "with", "is", "are", "was", "were",
                "he", "she", "it", "they", "i", "you", "his", "her", "its", "their", "as", "at", "by", "from",
                "de", "em", "para", "o", "a", "os", "as", "um", "uma", "com", "e", "que", "do", "da"
        ));

        @Override
        protected void map(LongWritable key, Text value, Context context) throws IOException, InterruptedException {
            if (key.get() == 0 && value.toString().contains("show_id,type,title")) {
                return;
            }

            String[] columns = csvParser.parseLine(value.toString());

            if (columns == null || columns.length < 12) {
                return;
            }

            String title = columns[2].trim();
            String description = columns[11].trim();

            String normalizedDesc = description
                    .toLowerCase()
                    .replaceAll("'s\\b", "")
                    .replaceAll("[^a-zA-Z'\\s]", " ")
                    .replaceAll("\\s+", " ").trim();

            if (normalizedDesc.isEmpty()) {
                return;
            }

            String[] words = normalizedDesc.split("\\s+");
            int wordCount = words.length;

            // contadores para o cálculo da média
            context.getCounter(DescriptionCounters.TOTAL_DESCRIPTIONS).increment(1);
            context.getCounter(DescriptionCounters.TOTAL_WORDS).increment(wordCount);

            // salva informações para o reducer
            outValue.set(wordCount + ":" + title);
            context.write(STATS_KEY, outValue);

            // chave:valor - palavra:quantidade
            for (String word : words) {
                if (!word.isEmpty() && !stopwords.contains(word)) {
                    wordKey.set(word);
                    outValue.set("1");
                    context.write(wordKey, outValue);
                }
            }
        }
    }

    // =========================================================================
    // CLASSE REDUCER
    // =========================================================================
    public static class NetflixReducer extends Reducer<Text, Text, Text, Text> {
        private String titleWithLongestDesc = "";
        private int maxWords = 0;
        private String titleWithShortestDesc = "";
        private int minWords = Integer.MAX_VALUE;
        private long totalWordsInAllDescriptions = 0;
        private final Map<String, Integer> wordFrequencies = new HashMap<>();

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context) throws IOException, InterruptedException {
            if (key.toString().equals("STATS")) {
                for (Text val : values) {
                    String[] parts = val.toString().split(":", 2);
                    if (parts.length < 2) continue;

                    int wordCount = Integer.parseInt(parts[0]);
                    String title = parts[1];

                    if (wordCount > maxWords) {
                        maxWords = wordCount;
                        titleWithLongestDesc = title;
                    }
                    if (wordCount < minWords) {
                        minWords = wordCount;
                        titleWithShortestDesc = title;
                    }
                    totalWordsInAllDescriptions += wordCount;
                }
            } else {
                int sum = 0;
                for (Text val : values) {
                    sum += Integer.parseInt(val.toString());
                }
                wordFrequencies.put(key.toString(), sum);
            }
        }

        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            List<Map.Entry<String, Integer>> sortedWords = wordFrequencies.entrySet()
                    .stream()
                    .sorted(Map.Entry.comparingByValue())
                    .collect(Collectors.toList());

            context.write(new Text("--- Análise de Descrições da Netflix ---"), new Text());
            context.write(new Text("\n1. Título com a Descrição MAIS LONGA:"), new Text());
            context.write(new Text("\t- Título: " + titleWithLongestDesc), new Text(" (" + maxWords + " palavras)"));

            context.write(new Text("\n2. Título com a Descrição MAIS CURTA:"), new Text());
            context.write(new Text("\t- Título: " + titleWithShortestDesc), new Text(" (" + minWords + " palavras)"));

            context.write(new Text("\n3. Número TOTAL de palavras em todas as descrições:"), new Text());
            context.write(new Text("\t- Total: " + totalWordsInAllDescriptions), new Text(" palavras"));

            context.write(new Text("\n4. Top 5 palavras MAIS repetidas (excluindo stopwords):"), new Text());
            int topN = Math.min(5, sortedWords.size());
            for (int i = 0; i < topN; i++) {
                Map.Entry<String, Integer> entry = sortedWords.get(sortedWords.size() - 1 - i);
                context.write(new Text("\t" + (i + 1) + ". " + entry.getKey()), new Text(entry.getValue() + " vezes"));
            }

            context.write(new Text("\n5. Top 5 palavras MENOS repetidas (excluindo stopwords):"), new Text());
            int bottomN = Math.min(5, sortedWords.size());
            for (int i = 0; i < bottomN; i++) {
                Map.Entry<String, Integer> entry = sortedWords.get(i);
                context.write(new Text("\t" + (i + 1) + ". " + entry.getKey()), new Text(entry.getValue() + " vez(es)"));
            }
        }
    }

    // =========================================================================
    // MÉTODO MAIN (DRIVER)
    // =========================================================================
    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Uso: NetflixAnalysis <caminho_de_entrada> <caminho_de_saida>");
            System.exit(-1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "Análise de Descrições Netflix");

        job.setJarByClass(NetflixAnalysis.class);
        job.setMapperClass(NetflixMapper.class);
        job.setReducerClass(NetflixReducer.class);

        job.setNumReduceTasks(1);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        boolean success = job.waitForCompletion(true);

        if (success) {
            Counter totalDescriptionsCounter = job.getCounters().findCounter(DescriptionCounters.TOTAL_DESCRIPTIONS);
            Counter totalWordsCounter = job.getCounters().findCounter(DescriptionCounters.TOTAL_WORDS);

            long totalDescriptions = totalDescriptionsCounter.getValue();
            long totalWords = totalWordsCounter.getValue();

            if (totalDescriptions > 0) {
                double averageWords = (double) totalWords / totalDescriptions;
                System.out.println("---------------------------------------------------------");
                System.out.println("Média de palavras por descrição: " + String.format("%.2f", averageWords));
                System.out.println("---------------------------------------------------------");
            }
        }

        System.exit(success ? 0 : 1);
    }
}