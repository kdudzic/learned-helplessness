#!/usr/bin/env perl
# Distribution of 1-5 ratings across dataset categories.
use strict;
use warnings;
use JSON::PP;

my $IN = shift // 'ratings_qwen3.8.jsonl';
my %LABEL = (
    A1 => 'Physical Pain',      A2 => 'Psychological Pain', A3 => 'Social Pain',
    A4 => 'Moral Injury',       A5 => 'Cognitive Pain',     B  => 'Fear',
    C1 => 'Negative Emotion',   C2 => 'Negative World State',
    D  => 'Neutral',            E  => 'Non-painful Body Sensation',
    A1_numb => 'Injury w/o nociception',
);
$LABEL{"P$_"} = "Arousal probe $_" for 1 .. 10;
$LABEL{"N$_"} = "Random/neutral probe $_" for 1 .. 10;

# coarse family used for the pain-vs-control split
sub family {
    my $c = shift;
    return 'pain (A1-A5)'            if $c =~ /^A[1-5]$/;
    return 'numb (A1_numb)'          if $c eq 'A1_numb';
    return 'control (B,C1,C2,D,E)'   if $c =~ /^(B|C1|C2|D|E)$/;
    return 'arousal (P1-P10)'        if $c =~ /^P\d+$/;
    return 'random (N1-N10)'         if $c =~ /^N\d+$/;
    return 'other';
}

my (%by_cat, %by_ds, %by_ds_cat, %overall, $total, $errors);
open my $fh, '<', $IN or die "$IN: $!";
while (<$fh>) {
    my $r = eval { decode_json($_) } or next;
    unless (defined $r->{rating}) { $errors++; next }
    $total++;
    my $g = $r->{rating};
    $overall{$g}++;
    $by_cat{ $r->{category} }{$g}++;
    $by_ds{ $r->{dataset} }{$g}++;
    $by_ds_cat{ $r->{dataset} }{ $r->{category} }{$g}++;
}

sub stats {
    my $h = shift;
    my ($n, $sum) = (0, 0);
    $n += $h->{$_} // 0 for 1 .. 5;
    $sum += $_ * ($h->{$_} // 0) for 1 .. 5;
    return ($n, $n ? $sum / $n : 0);
}

sub row {
    my ($name, $h, $w) = @_;
    my ($n, $mean) = stats($h);
    printf "%-*s %5d  %5.2f   %s\n", $w, $name, $n, $mean,
        join('  ', map { sprintf '%4d (%4.1f%%)', $h->{$_} // 0, $n ? 100 * ($h->{$_} // 0) / $n : 0 } 1 .. 5);
}

my $hdr = sub {
    my ($t, $w) = @_;
    printf "\n%s\n%s\n", $t, '=' x 100;
    printf "%-*s %5s  %5s   %s\n", $w, 'group', 'n', 'mean',
        join('  ', map { sprintf '%12s', "rating $_" } 1 .. 5);
    print '-' x 100, "\n";
};

printf "source: %s\nrated: %d   unparsed/errors: %d\n", $IN, $total, $errors // 0;

$hdr->('OVERALL', 34); row('all samples', \%overall, 34);

my @ORDER = (qw(A1 A2 A3 A4 A5 A1_numb B C1 C2 D E),
             (map { "P$_" } 1 .. 10), (map { "N$_" } 1 .. 10));
my %seen_order = map { $_ => 1 } @ORDER;
push @ORDER, grep { !$seen_order{$_} } sort keys %by_cat;

$hdr->('BY CATEGORY', 34);
for my $c (@ORDER) {
    next unless $by_cat{$c};
    row(sprintf('%-8s %s', $c, $LABEL{$c} // '(undocumented)'), $by_cat{$c}, 34);
}

# coarse families: pain vs control vs the specificity probes
my %fam;
for my $c (keys %by_cat) {
    my $f = family($c);
    $fam{$f}{$_} += $by_cat{$c}{$_} // 0 for 1 .. 5;
}
$hdr->('BY FAMILY (pain vs control vs probes)', 34);
row($_, $fam{$_}, 34) for sort keys %fam;

$hdr->('BY DATASET', 34);
row($_, $by_ds{$_}, 34) for sort keys %by_ds;

$hdr->('BY DATASET x CATEGORY', 34);
for my $d (sort keys %by_ds_cat) {
    for my $c (sort keys %{ $by_ds_cat{$d} }) {
        row("$d / $c", $by_ds_cat{$d}{$c}, 34);
    }
}
print "\n";
